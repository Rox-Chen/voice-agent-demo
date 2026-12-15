"""Bailian Beijing real-time ASR and streaming Chat Completions."""

import asyncio
import json
import logging
import re
import ssl
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
from aiohttp import ClientError, ClientTimeout, ClientWSTimeout, TCPConnector, WSMsgType, WSServerHandshakeError

from .reply import PROMPT
from .turn import RATE, RecoveredTranscript

ASR_MODEL = "fun-asr-realtime"
CHAT_MODEL = "deepseek-r1-distill-qwen-1.5b"
TTS_MODEL = "qwen-audio-3.1-tts-flash"
TTS_VOICE = "longanhuan_v3.1"
TTS_RATE = 24_000
SERIAL_QUEUE_GRACE = .30
SENTENCE = re.compile(r".{6,}?[。！？!?\n]", re.DOTALL)
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ASRFinal:
    text: str | None
    status: str


def bailian_connector():
    context = ssl.create_default_context()
    system_bundle = Path("/etc/ssl/cert.pem")
    if not context.cert_store_stats()["x509_ca"] and system_bundle.is_file():
        context.load_verify_locations(cafile=str(system_bundle))
    return TCPConnector(ssl=context)


class BailianASR:
    """Send each locally admitted utterance while the caller is still speaking."""

    def __init__(self, session, url, key, *, model=ASR_MODEL, final_timeout=.22, reuse_connection=False):
        self.session = session
        self.url = url
        self.headers = {"Authorization": f"Bearer {key}"}
        self.final_timeout = final_timeout
        self.model = model
        self.loop = asyncio.get_running_loop()
        self.queue = None
        self.task = None
        self.result = None
        self.admitted = None
        self.draining = set()
        self.overflow = False
        self.reuse_connection = reuse_connection
        self.connection = None
        self.connection_lock = asyncio.Lock()

    def feed(self, pcm):
        # TurnEngine runs on the audio worker thread. The queue belongs to aiohttp's loop.
        self.loop.call_soon_threadsafe(self.feed_nowait, pcm)

    def feed_nowait(self, pcm):
        if self.task is None:
            self.queue = asyncio.Queue(maxsize=96)
            self.overflow = False
            self.result = self.loop.create_future()
            self.admitted = asyncio.Event() if self.reuse_connection else None
            self.task = asyncio.create_task(self._transcribe(self.queue, self.result, self.admitted))
            self.draining.add(self.task)
            self.task.add_done_callback(self.draining.discard)
        if self.task.done() or self.overflow:
            return
        try:
            self.queue.put_nowait(pcm)
        except asyncio.QueueFull:
            self.overflow = True

    def finish_segment(self, *, with_status=False):
        """Seal the current audio queue before admitting the next segment."""
        task, self.task = self.task, None
        queue, self.queue = self.queue, None
        result, self.result = self.result, None
        admitted, self.admitted = self.admitted, None
        if task is None:
            return None
        if self.overflow or queue.full():
            task.cancel()
            return None
        queue.put_nowait(None)
        return asyncio.create_task(self._wait_final(task, result, admitted, with_status))

    async def finish(self):
        pending = self.finish_segment()
        return await pending if pending is not None else None

    async def _wait_final(self, task, result, admitted, with_status):
        timeout_status = "queue_timeout"
        final_timeout = self.final_timeout
        try:
            # A segment can finish locally while the previous task still owns
            # the serial connection. Bound that wait separately from its final.
            if admitted is not None and not admitted.is_set():
                queued_at = self.loop.time()
                await asyncio.wait_for(admitted.wait(), final_timeout)
                queued_s = self.loop.time() - queued_at
                final_timeout -= max(0, queued_s - SERIAL_QUEUE_GRACE)
            timeout_status = "timeout"
            final = await asyncio.wait_for(asyncio.shield(result), final_timeout)
        except TimeoutError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            LOG.info("百炼 ASR 超时（%s）。", timeout_status)
            final = ASRFinal(None, timeout_status)
        except asyncio.CancelledError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        return final if with_status else final.text

    async def close(self):
        self.task = self.queue = self.result = self.admitted = None
        draining = tuple(self.draining)
        for task in draining:
            task.cancel()
        await asyncio.gather(*draining, return_exceptions=True)
        if self.connection is not None:
            await self.connection.close()
            self.connection = None

    async def _connect(self):
        return await self.session.ws_connect(
            self.url, headers=self.headers, timeout=ClientWSTimeout(ws_close=.15),
            max_msg_size=256 * 1024)

    async def _transcribe(self, queue, result, admitted):
        try:
            if admitted is not None:
                async with self.connection_lock:
                    admitted.set()
                    final = await self._serial_task(queue)
            else:
                async with asyncio.timeout(20):
                    ws = await self._connect()
                    try:
                        acknowledged, text = await self._recognize_task(ws, queue)
                        final = ASRFinal(text, "acknowledged" if acknowledged else "transport")
                        result.set_result(final)
                    finally:
                        await ws.close()
            if not result.done():
                result.set_result(final)
        except (ClientError, OSError, TimeoutError, TypeError, ValueError, KeyError) as error:
            LOG.info("百炼 ASR 未返回可用转写（%s），使用本地转写。", type(error).__name__)
        finally:
            if not result.done():
                result.set_result(ASRFinal(None, "transport"))

    async def _serial_task(self, queue):
        acknowledged = False
        replay = []
        try:
            async with asyncio.timeout(20):
                for _ in range(2):
                    if self.connection is None or self.connection.closed:
                        try:
                            self.connection = await self._connect()
                        except WSServerHandshakeError as error:
                            if not 500 <= error.status < 600:
                                raise
                            continue
                    try:
                        acknowledged, text = await self._recognize_task(self.connection, queue, replay)
                    except (ClientError, OSError):
                        acknowledged, text = False, None
                    if acknowledged:
                        return ASRFinal(text, "acknowledged")
                    await self.connection.close()
                    self.connection = None
                return ASRFinal(None, "transport")
        finally:
            if not acknowledged and self.connection is not None:
                await self.connection.close()
                self.connection = None

    async def _recognize_task(self, ws, queue, replay=None):
        task_id = uuid4().hex

        def command(action, payload):
            return {"header": {"action": action, "task_id": task_id, "streaming": "duplex"},
                    "payload": payload}

        parameters = {"format": "pcm", "sample_rate": 16000, "language_hints": ["zh"],
                      "max_sentence_silence": 320}
        await ws.send_json(command("run-task", {
            "task_group": "audio", "task": "asr", "function": "recognition", "model": self.model,
            "parameters": parameters, "input": {},
        }))
        while True:
            message = await ws.receive(timeout=2)
            if message.type != WSMsgType.TEXT:
                return False, None
            started = message.json().get("header", {})
            if started.get("task_id") == task_id:
                break
        if started.get("event") != "task-started":
            return False, None

        async def send_audio():
            if replay is not None:
                for pcm in replay:
                    if pcm is not None:
                        await ws.send_bytes(pcm)
            if not replay or replay[-1] is not None:
                while True:
                    pcm = await queue.get()
                    if replay is not None:
                        replay.append(pcm)
                    if pcm is None:
                        break
                    await ws.send_bytes(pcm)
            await ws.send_json(command("finish-task", {"input": {}}))

        sender = asyncio.create_task(send_audio())
        segments = []
        try:
            async for message in ws:
                if message.type != WSMsgType.TEXT:
                    continue
                response = message.json()
                header = response.get("header", {})
                if header.get("task_id") != task_id:
                    continue
                event = header.get("event")
                if event == "task-finished":
                    return True, "".join(segments).strip() or None
                if event == "task-failed":
                    LOG.info("百炼 ASR 任务失败（%s）。", header.get("error_code") or "unknown")
                    return False, None
                if event == "result-generated":
                    sentence = response["payload"]["output"]["sentence"]
                    if sentence.get("sentence_end") and not sentence.get("heartbeat"):
                        segments.append(sentence.get("text") or "")
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
        return False, None


class RecoveringSegmentASR:
    """Recover a failed cloud task using its exact PCM and one local decode."""

    def __init__(self, cloud, local_asr, observe=lambda *args, **kwargs: None):
        self.cloud = cloud
        self.local_asr = local_asr
        self.observe = observe
        self.buffer = bytearray()
        self.local_lock = asyncio.Lock()
        self.pending = set()

    def feed_nowait(self, pcm):
        self.cloud.feed_nowait(pcm)
        if self.buffer is not None:
            if len(self.buffer) + len(pcm) <= 12 * RATE * 2:
                self.buffer.extend(pcm)
            else:
                self.buffer = None

    def finish_segment(self):
        audio, self.buffer = self.buffer, bytearray()
        cloud = self.cloud.finish_segment(with_status=True)
        if cloud is None and not audio:
            return None
        task = asyncio.create_task(self._finish(cloud, audio))
        self.pending.add(task)

        def settled(done):
            self.pending.discard(done)
            if cloud is not None and not cloud.done():
                cloud.cancel()

        task.add_done_callback(settled)
        return task

    async def _finish(self, cloud, audio):
        final = await cloud if cloud is not None else ASRFinal(None, "not_queued")
        if final.status == "acknowledged" or not audio:
            return final.text
        try:
            async with self.local_lock:
                text = await asyncio.to_thread(self._decode, audio)
        except (OSError, RuntimeError, ValueError):
            self.observe("segment_asr_fallback", reason=final.status, status="failed")
            return None
        self.observe("segment_asr_fallback", reason=final.status, status="recovered" if text else "empty")
        return RecoveredTranscript(text) if text else None

    def _decode(self, audio):
        stream = self.local_asr()
        stream.feed(np.frombuffer(audio, "<i2").astype(np.float32) / 32768)
        return stream.finish().strip()

    async def close(self):
        self.buffer = bytearray()
        tasks = tuple(self.pending)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.cloud.close()


class BailianSpeech:
    """Open the streaming synthesis task while the text model is generating."""

    def __init__(self, session, url, key, model, voice):
        self.session = session
        self.url = url
        self.headers = {"Authorization": f"Bearer {key}"}
        self.model = model
        self.voice = voice

    async def __call__(self, generate, emit=None, *, observe=None, fallback=None, first_pcm_timeout=.65):
        text_task = asyncio.create_task(generate)
        first_pcm = asyncio.get_running_loop().create_future()
        cloud = asyncio.create_task(self._synthesize(text_task, first_pcm, emit, observe))
        local = None
        try:
            if fallback is None:
                return await cloud
            text = await text_task
            # Once text is available, count all remaining cloud work toward
            # the first-PCM deadline, including connection and task startup.
            await asyncio.wait((cloud, first_pcm), timeout=first_pcm_timeout,
                               return_when=asyncio.FIRST_COMPLETED)
            if first_pcm.done():
                return await cloud
            # An already-running cloud task can still deliver before local
            # speech is ready. Only the winner may send PCM to the call.
            if observe is not None:
                observe("tts_local_start")
            local = asyncio.create_task(fallback(text))
            await asyncio.wait((cloud, first_pcm, local), return_when=asyncio.FIRST_COMPLETED)
            if first_pcm.done():
                return await cloud
            reason = "first_pcm_timeout"
            if cloud.done():
                try:
                    return cloud.result()
                except RuntimeError:
                    reason = "cloud_unavailable"
            try:
                text, rate, pcm = await local
            except (OSError, RuntimeError, ValueError):
                if not cloud.done() or first_pcm.done():
                    return await cloud
                raise
            cloud.cancel()
            if observe is not None:
                observe("tts_fallback", reason=reason)
            if emit is not None:
                await emit(text, rate, pcm)
            return text, rate, pcm
        finally:
            tasks = (cloud, text_task) if local is None else (cloud, text_task, local)
            for task in tasks:
                if not task.cancelling():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _synthesize(self, text_task, first_pcm, emit, observe):
        task_id = uuid4().hex

        def command(action, payload):
            return {"header": {"action": action, "task_id": task_id, "streaming": "duplex"},
                    "payload": payload}

        try:
            async with asyncio.timeout(9), self.session.ws_connect(
                    self.url, headers=self.headers, timeout=ClientWSTimeout(ws_close=.15)) as ws:
                await ws.send_json(command("run-task", {
                    "task_group": "audio", "task": "tts", "function": "SpeechSynthesizer",
                    "model": self.model,
                    "parameters": {"voice": self.voice, "text_type": "PlainText", "format": "pcm",
                                   "sample_rate": TTS_RATE},
                    "input": {},
                }))
                ready = await ws.receive(timeout=3)
                header = ready.json().get("header", {}) if ready.type is WSMsgType.TEXT else {}
                if header.get("event") != "task-started" or header.get("task_id") != task_id:
                    raise RuntimeError("百炼语音合成任务未启动。")
                if observe is not None:
                    observe("tts_ready")
                text = await asyncio.shield(text_task)
                if observe is not None:
                    observe("tts_submit")
                await ws.send_json(command("continue-task", {"input": {"text": text}}))
                await ws.send_json(command("finish-task", {"input": {}}))
                pcm = bytearray()
                while True:
                    message = await ws.receive()
                    if message.type in {WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.CLOSING, WSMsgType.ERROR}:
                        break
                    if message.type is WSMsgType.BINARY and message.data:
                        if len(message.data) % 2:
                            raise RuntimeError("百炼返回了不完整的 PCM 样本。")
                        if not pcm:
                            first_pcm.set_result(None)
                        pcm.extend(message.data)
                        if emit is not None:
                            await emit(text, TTS_RATE, message.data)
                    elif message.type is WSMsgType.TEXT:
                        header = message.json().get("header", {})
                        if header.get("task_id") != task_id:
                            continue
                        if header.get("event") == "task-failed":
                            raise RuntimeError("百炼语音合成任务失败。")
                        if header.get("event") == "task-finished" and pcm:
                            if observe is not None:
                                observe("tts_done")
                            return text, TTS_RATE, bytes(pcm)
                raise RuntimeError("百炼语音合成未完整返回。")
        except (ClientError, OSError, TimeoutError, ValueError) as error:
            status = getattr(error, "status", None)
            detail = f"HTTP {status}" if status else type(error).__name__
            raise RuntimeError(f"百炼语音合成连接失败（{detail}）。") from error


class BailianChat:
    def __init__(self, session, url, key, model):
        self.session = session
        self.url = url
        self.headers = {"Authorization": f"Bearer {key}"}
        self.model = model

    async def __call__(self, history, *, clarify=False, observe=None):
        messages = [*history[-5:]]
        prompt = PROMPT + "回复只用一句话，尽量在20字内。"
        if clarify:
            prompt += "当前话轮已经结束，最后一条转写可能残缺。能理解就回答，不确定就结合上下文追问具体一点。"
        if not messages[-1]["content"].strip():
            messages[-1] = {**messages[-1], "content": "（本轮语音已经结束，未识别出文字。）"}
        # The hosted DeepSeek distill model expects the instruction in the user message.
        reasoning_only = self.model.startswith("deepseek-r1")
        if reasoning_only:
            instruction = "请用20字内的中文口语直接回答。问题："
            if clarify:
                instruction = f"{prompt}\n用户转写："
            messages[-1] = {**messages[-1], "content": instruction + messages[-1]["content"]}
        else:
            messages.insert(0, {"role": "system", "content": prompt})
        payload = {"model": self.model, "messages": messages, "stream": True,
                   "max_tokens": 384 if reasoning_only else 64}
        if self.model.startswith("qwen") and "instruct" not in self.model:
            payload["enable_thinking"] = False
        spoken = ""
        start = asyncio.get_running_loop().time()
        if observe is not None:
            observe("llm_request")
        try:
            async with self.session.post(self.url, headers=self.headers, json=payload,
                                         timeout=ClientTimeout(total=7, connect=2)) as response:
                response.raise_for_status()
                async for line in response.content:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    choices = json.loads(data).get("choices") or []
                    if not choices:
                        continue
                    text = choices[0].get("delta", {}).get("content")
                    if text:
                        if not spoken:
                            elapsed = asyncio.get_running_loop().time() - start
                            LOG.info("百炼 LLM 首个可播文本 %.0f ms", elapsed * 1000)
                            if observe is not None:
                                observe("llm_first_text", duration_ms=round(elapsed * 1000))
                        spoken += text
                        if sentence := SENTENCE.match(spoken.strip()):
                            spoken = sentence.group().strip()
                            break
                        if len(spoken) >= 100:
                            break
        except (ClientError, OSError, TimeoutError, ValueError) as error:
            if not spoken.strip():
                status = getattr(error, "status", None)
                detail = f"HTTP {status}" if status else type(error).__name__
                raise RuntimeError(f"百炼回复请求失败（{detail}）。") from error
        if not spoken.strip():
            raise RuntimeError("百炼未返回可播的答复。")
        if observe is not None:
            observe("llm_done", duration_ms=round((asyncio.get_running_loop().time() - start) * 1000))
        return spoken.strip()[:100]

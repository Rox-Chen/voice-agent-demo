"""Generate short local replies and turn system speech into browser PCM."""

import asyncio
import json
import logging
import shutil
import tempfile
import wave
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout

PROMPT = ("你是正在打语音电话的普通话助手。结合最近几轮回答用户；"
          "只说一两句简洁的口语，不用 Markdown。听不清时请用户重说。")
CLARIFY = "我没听清后半句，可以再说一遍吗？"
LOG = logging.getLogger(__name__)
NATIVE_ERRORS = (OSError, ValueError, RuntimeError, wave.Error, EOFError)


async def _kill_and_drain(process):
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    await process.communicate()


async def _command(*args):
    process = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE
    )
    try:
        async with asyncio.timeout(15):
            _, error = await process.communicate()
    except (asyncio.CancelledError, TimeoutError):
        await _kill_and_drain(process)
        raise
    if process.returncode:
        raise RuntimeError(error.decode(errors="replace").strip() or f"{args[0]} failed")


async def synthesize(text, voice):
    with tempfile.TemporaryDirectory(prefix="webcall-") as folder:
        aiff, wav = Path(folder) / "speech.aiff", Path(folder) / "speech.wav"
        await _command("/usr/bin/say", "-v", voice, "-o", str(aiff), "--", text)
        return await _convert_pcm(aiff, wav)


async def _convert_pcm(source, wav):
    await _command("/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@24000",
                   "-c", "1", str(source), str(wav))
    with wave.open(str(wav), "rb") as audio:
        pcm = audio.readframes(audio.getnframes())
        if not pcm:
            raise RuntimeError("语音合成没有返回音频。")
        return audio.getframerate(), pcm


class NativeSpeech:
    """Keep one local speech process warm and serialize its request/response pipe."""

    def __init__(self, executable):
        self.executable = executable
        self._lock = asyncio.Lock()
        self._process = None
        self._closed = False

    async def synthesize(self, text, voice):
        with tempfile.TemporaryDirectory(prefix="webcall-native-") as folder:
            caf, wav = Path(folder) / "speech.caf", Path(folder) / "speech.wav"
            async with self._lock:
                if self._closed:
                    raise RuntimeError("原生语音进程已关闭。")
                try:
                    async with asyncio.timeout(4):
                        await self._write_caf(text, voice, caf)
                except (asyncio.CancelledError, OSError, ValueError, RuntimeError):
                    # A cancelled request can still produce a response on this pipe.
                    await self._stop()
                    raise
            return await _convert_pcm(caf, wav)

    async def _write_caf(self, text, voice, output):
        if self._process is None or self._process.returncode is not None:
            self._process = await asyncio.create_subprocess_exec(
                str(self.executable), stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
        process = self._process
        request = json.dumps({"text": text, "voice": voice, "path": str(output)}, ensure_ascii=False)
        process.stdin.write((request + "\n").encode("utf-8"))
        await process.stdin.drain()
        response = await process.stdout.readline()
        if not response:
            raise RuntimeError("原生语音进程已退出。")
        result = json.loads(response)
        if not isinstance(result, dict) or result.get("ok") is not True:
            raise RuntimeError("原生语音进程无法合成当前音色。")

    async def _stop(self):
        process, self._process = self._process, None
        if process is not None:
            await _kill_and_drain(process)

    async def close(self):
        async with self._lock:
            self._closed = True
            await self._stop()


class Reply:
    def __init__(self, voice="Tingting", model="qwen2.5:1.5b", echo=False, *, native=None):
        if not shutil.which("say") or not shutil.which("afconvert"):
            raise RuntimeError("需要 macOS 的 say 和 afconvert。")
        self.voice = voice
        self.model = model
        self.echo = echo
        self.native = native

    async def warmup(self):
        if self.native is None:
            return
        try:
            await self.native.synthesize(CLARIFY, self.voice)
        except NATIVE_ERRORS as error:
            await self._fallback(error)
        else:
            LOG.info("已预热 macOS 原生语音合成。")

    async def close(self):
        if self.native is not None:
            await self.native.close()

    async def _fallback(self, error):
        LOG.warning("原生语音不可用，切回 say：%s", error)
        native, self.native = self.native, None
        if native is not None:
            await native.close()

    async def __call__(self, history):
        if not history:
            text = CLARIFY
        elif self.echo:
            text = f"我听到的是：{history[-1]['content']}"
        else:
            try:
                async with ClientSession(timeout=ClientTimeout(total=25)) as http:
                    async with http.post("http://127.0.0.1:11434/api/chat", json={
                        "model": self.model,
                        "stream": False,
                        "messages": [{"role": "system", "content": PROMPT}, *history[-8:]],
                        "options": {"num_predict": 64, "num_ctx": 2048, "temperature": .2},
                    }) as result:
                        result.raise_for_status()
                        text = (await result.json())["message"]["content"].strip()
            except Exception as error:
                raise RuntimeError(f"本地 Ollama 无法回答，请确认服务已启动并下载了 {self.model}。") from error
        if not text:
            text = CLARIFY
        return await self.synthesize_text(text)

    async def synthesize_text(self, text):
        text = text[:180]
        if self.native is not None:
            try:
                rate, pcm = await self.native.synthesize(text, self.voice)
                return text, rate, pcm
            except NATIVE_ERRORS as error:
                await self._fallback(error)
        rate, pcm = await synthesize(text, self.voice)
        return text, rate, pcm

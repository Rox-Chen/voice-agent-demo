import asyncio
import threading
import unittest
from pathlib import Path

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from voice_demo.policy import Decision
from voice_demo.server import create_app
from voice_demo.settings import CallSettings
from voice_demo.turn import Interruption, TurnEvent


class ScriptedTurn:
    def feed(self, samples):
        return [TurnEvent(Decision.WAIT, "", 512, 256, .4, audio_threshold=.29),
                TurnEvent(Decision.ANSWER, "周五下午", 512, 320, .4)]

    def reset(self):
        pass


class BrowserProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_asr_recovery_requires_review_before_request(self):
        from voice_demo.turn import RecoveredTranscript

        heard = []

        class Segments:
            manual_active = False
            received_sample = 0
            last_boundary = 0

            async def feed(self, audio, *, listening):
                self.received_sample += len(audio)
                if listening:
                    self.last_boundary = self.received_sample
                    return RecoveredTranscript("帮我查一下周五的天气。")

            def discard_manual_speaker(self):
                pass

            async def close(self):
                pass

        async def speak(history):
            heard.append(history[-1]["content"])
            return "收到。", 24000, bytes(480)

        app = create_app(ScriptedTurn, speak, make_segmented=lambda _: Segments())
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect('/call?segments=1', headers={"Origin": origin}) as call:
                await call.receive_json(timeout=1)
                await call.send_bytes(bytes(1024))
                first = await call.receive_json(timeout=1)
                self.assertEqual((first["state"], first["source"]), ("review", "asr_fallback"))
                await call.send_json({"type": "manual_turn_discard", "review_id": first["review_id"]})
                self.assertEqual((await call.receive_json(timeout=1))["state"], "discarded")
                self.assertEqual(heard, [])

                await call.send_bytes(bytes(1024))
                second = await call.receive_json(timeout=1)
                await call.send_json({"type": "manual_turn_confirm", "review_id": first["review_id"]})
                self.assertEqual(await call.receive_json(timeout=1), second)
                await call.send_json({"type": "manual_turn_confirm", "review_id": second["review_id"]})
                self.assertEqual((await call.receive_json(timeout=1))["type"], "thinking")
                self.assertEqual((await call.receive_json(timeout=1))["type"], "speech")
                await call.receive_bytes(timeout=1)
        self.assertEqual(heard, ["帮我查一下周五的天气。"])

    async def test_segment_route_submits_one_completed_transcript(self):
        heard = []

        class Segments:
            manual_active = False
            received_sample = 0
            last_boundary = 0

            async def feed(self, audio, *, listening):
                self.received_sample += len(audio)
                if listening and self.received_sample == 2 * len(audio):
                    self.last_boundary = len(audio)
                    return "查一下北京的天气。"

            async def close(self):
                pass

        async def speak(history):
            heard.append(history[-1]["content"])
            return "收到。", 24000, bytes(480)

        app = create_app(ScriptedTurn, speak, make_segmented=lambda observe: Segments())
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/call?segments=1", headers={"Origin": origin}) as call:
                self.assertTrue((await call.receive_json(timeout=1))["segments"])
                for _ in range(3):
                    await call.send_bytes(bytes(1024))
                event = await call.receive_json(timeout=1)
                self.assertEqual((event["type"], event["text"]), ("thinking", "查一下北京的天气。"))
                self.assertEqual((await call.receive_json(timeout=1))["type"], "speech")
                await call.receive_bytes(timeout=1)
        self.assertEqual(heard, ["查一下北京的天气。"])

    async def test_manual_fallback_is_explicit_and_marked_in_llm_log(self):
        import json
        import tempfile

        from voice_demo.speaker_segments import SegmentCall

        class Model:
            frame_samples = 512

            def feed(self, samples):
                return [[.9, .9]]

            def reset(self):
                pass

        class ASR:
            def __init__(self):
                self.frames = []
                self.final = None

            def feed_nowait(self, pcm):
                self.frames.append(pcm)

            def finish_segment(self):
                if not self.frames:
                    return None
                self.final = asyncio.get_running_loop().create_future()
                return self.final

            async def close(self):
                pass

        async def speak(*args):
            self.fail("expected the streaming provider")

        async def stream_reply(history, emit, *, clarify, observe):
            self.assertEqual(history[-1]["content"], "我想问一下")
            self.assertFalse(clarify)
            observe("llm_request")
            return "收到。", 24000, bytes(480)

        asr = ASR()
        chunk = b"\x01\x00" * 512
        with tempfile.TemporaryDirectory() as root:
            app = create_app(ScriptedTurn, speak, stream_reply=stream_reply, recording_dir=Path(root),
                             recording_settings={"speaker_segments_device": "mps"},
                             make_segmented=lambda observe: SegmentCall(Model(), asr, lambda text: 0, observe))
            async with TestClient(TestServer(app)) as client:
                origin = str(client.make_url("/")).rstrip("/")
                async with client.ws_connect("/call?segments=1", headers={"Origin": origin}) as call:
                    await call.receive_json(timeout=1)
                    await call.send_json({"type": "manual_turn_submit"})
                    self.assertEqual((await call.receive_json(timeout=1))["state"], "idle")
                    await call.send_bytes(bytes(1024))
                    await call.send_json({"type": "manual_turn_start"})
                    self.assertEqual((await call.receive_json(timeout=1))["state"], "recording")
                    await call.send_json({"type": "gap"})
                    self.assertEqual((await call.receive_json(timeout=1))["state"], "gap")
                    await call.send_json({"type": "manual_turn_start"})
                    self.assertEqual((await call.receive_json(timeout=1))["state"], "recording")
                    await call.send_bytes(chunk)
                    await call.send_json({"type": "manual_turn_submit"})
                    self.assertEqual((await call.receive_json(timeout=1))["state"], "finalizing")
                    await call.send_json({"type": "manual_turn_submit"})
                    self.assertEqual((await call.receive_json(timeout=1))["state"], "finalizing")
                    asr.final.set_result("背景杂音")
                    wrong = await call.receive_json(timeout=1)
                    self.assertEqual((wrong["state"], wrong["text"]), ("review", "背景杂音"))
                    await call.send_json({"type": "manual_turn_discard", "review_id": wrong["review_id"]})
                    self.assertEqual((await call.receive_json(timeout=1))["state"], "discarded")
                    await call.send_json({"type": "manual_turn_start"})
                    self.assertEqual((await call.receive_json(timeout=1))["state"], "recording")
                    await call.send_bytes(chunk)
                    await call.send_json({"type": "manual_turn_submit"})
                    self.assertEqual((await call.receive_json(timeout=1))["state"], "finalizing")
                    asr.final.set_result("我想问一下")
                    review = await call.receive_json(timeout=1)
                    self.assertEqual((review["type"], review["state"], review["text"]),
                                     ("manual_turn", "review", "我想问一下"))
                    await call.send_json({"type": "manual_turn_confirm", "review_id": review["review_id"] + 1})
                    self.assertEqual((await call.receive_json(timeout=1))["state"], "review")
                    await call.send_json({"type": "manual_turn_confirm", "review_id": review["review_id"]})
                    reply = await call.receive_json(timeout=1)
                    self.assertEqual((reply["type"], reply["text"]), ("thinking", "我想问一下"))
                    self.assertEqual((await call.receive_json(timeout=1))["type"], "speech")
                    await call.receive_bytes(timeout=1)
                    await call.send_json({"type": "hangup"})
                    await call.receive(timeout=1)
            self.assertEqual(asr.frames, [chunk, chunk])
            path, = Path(root).glob("*/events.jsonl")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows[0]["settings"]["version"], "v0.3.0-alpha.34")
            self.assertEqual(rows[0]["settings"]["speaker_segments_device"], "mps")
            requests = [row for row in rows if row["type"] == "llm_request"]
            self.assertEqual([row["submission_source"] for row in requests], ["manual"])

    async def test_skim_is_opt_in_and_uses_target_audio_for_the_turn(self):
        received = []

        class Turn(ScriptedTurn):
            def feed(self, samples):
                received.append(float(samples[0]))
                return super().feed(samples)

        class Separator:
            def feed(self, samples):
                return np.full_like(samples, .125)

            def finish_turn(self):
                pass

        async def speak(history):
            return "收到。", 24000, bytes(480)

        app = create_app(lambda: Turn(), speak, make_primary=lambda options: Separator())
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            for route, expected in (("/call?skim=1", True), ("/call", False)):
                async with client.ws_connect(route, headers={"Origin": origin}) as call:
                    self.assertEqual((await call.receive_json(timeout=3))["skim"], expected)
                    await call.send_bytes(bytes(1024))
                    self.assertEqual((await call.receive_json(timeout=3))["type"], "thinking")
        self.assertEqual(received, [.125, 0.])

    async def test_settings_stay_available_during_slow_call_initialization(self):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()

        def initialize(options):
            loop.call_soon_threadsafe(started.set)
            release.wait(timeout=1)
            return ScriptedTurn()

        async def speak(history):
            return "收到。", 24000, bytes(480)

        app = create_app(initialize, speak, call_defaults=CallSettings(), has_rnnoise=True)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            connecting = asyncio.ensure_future(client.ws_connect("/call?denoise=rnnoise",
                                                                 headers={"Origin": origin}))
            try:
                await asyncio.wait_for(started.wait(), timeout=2)
                async with await asyncio.wait_for(client.get("/settings"), timeout=.5) as response:
                    self.assertEqual(response.status, 200)
                    self.assertFalse(connecting.done())
            finally:
                release.set()
                await (await connecting).close()

    async def test_call_continues_if_speaker_enrollment_times_out(self):
        class TimedOut:
            ready = False

            def enroll(self, samples):
                return "timeout"

        async def speak(history):
            return "收到。", 24000, bytes(480)

        app = create_app(ScriptedTurn, speak, make_personal_vad=lambda options: TimedOut())
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/call?pvad=1", headers={"Origin": origin}) as call:
                self.assertTrue((await call.receive_json(timeout=5))["pvad_enrollment"])
                await call.send_bytes(bytes(1024))
                self.assertEqual(await call.receive_json(timeout=5),
                                 {"type": "pvad_enrollment", "state": "fallback", "reason": "timeout"})
                await call.send_bytes(bytes(1024))
                self.assertEqual((await call.receive_json(timeout=5))["type"], "thinking")

    async def test_personal_vad_settings_and_local_enrollment_gate_the_call(self):
        received = []
        chosen = []

        class MeasuringTurn(ScriptedTurn):
            def feed(self, samples):
                received.append(bool(np.any(samples)))
                return []

        class SpeakerSession:
            ready = False

            def enroll(self, samples):
                self.ready = True
                return "ready"

            def filter(self, samples):
                return samples if samples[0] > .5 else np.zeros_like(samples)

        def make_speaker(settings):
            chosen.append(settings)
            return SpeakerSession()

        async def speak(history):
            self.fail("Audio probe did not contain a turn")

        app = create_app(lambda options: MeasuringTurn(), speak,
                         call_defaults=CallSettings(), make_personal_vad=make_speaker)
        async with TestClient(TestServer(app)) as client:
            settings = await client.get("/settings")
            self.assertTrue((await settings.json())["pvad"])
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/call?pvad=1&pvad_threshold=.4&pvad_hold_ms=192",
                                         headers={"Origin": origin}) as call:
                self.assertTrue((await call.receive_json(timeout=8))["pvad_enrollment"])
                await call.send_bytes(np.full(512, 24000, dtype="<i2").tobytes())
                self.assertEqual(await call.receive_json(timeout=8),
                                 {"type": "pvad_enrollment", "state": "ready"})
                self.assertEqual(received, [])
                self.assertEqual((chosen[0].pvad_threshold, chosen[0].pvad_hold_ms), (.4, 192))
                await call.send_bytes(np.full(512, 400, dtype="<i2").tobytes())
                await call.send_bytes(np.full(512, 24000, dtype="<i2").tobytes())
                await call.send_json({"type": "hangup"})
                await call.receive(timeout=8)
                self.assertEqual(received, [False, True])

    async def test_confirmed_barge_in_preserves_input_and_starts_next_turn(self):
        class ConfirmedInterruption:
            def reset(self):
                pass

            def feed(self, block, playback_text):
                self.playback_text = playback_text
                return Interruption('等一下', (block,))

        async def speak(history):
            return '助手在回答。', 24000, bytes(480)

        recognizer = ConfirmedInterruption()
        app = create_app(ScriptedTurn, speak, make_interruption=lambda settings: recognizer)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/call?voice_interrupt=1', headers={'Origin': origin}) as call:
                await call.receive_json(timeout=1)
                await call.send_json({'type': 'capture', 'echoCancellation': True})
                await call.send_bytes(bytes(1024))
                first = await call.receive_json(timeout=1)
                self.assertEqual((await call.receive_json(timeout=1))['type'], 'speech')
                await call.receive_bytes(timeout=1)
                await call.send_bytes(bytes(1024))
                self.assertEqual(await call.receive_json(timeout=1),
                                 {'type': 'reply_interrupted', 'reply_id': first['reply_id']})
                second = await call.receive_json(timeout=1)
                self.assertEqual(second['type'], 'thinking')
                self.assertGreater(second['reply_id'], first['reply_id'])
                self.assertEqual(recognizer.playback_text, '助手在回答。')

    async def test_segmented_barge_in_marks_buffer_without_replaying_microphone_frames(self):
        calls = []

        class Segments:
            manual_active = False
            received_sample = 0
            last_boundary = 0

            async def feed(self, samples, *, listening, interrupt_samples=0):
                self.received_sample += len(samples)
                calls.append((listening, interrupt_samples))
                if self.received_sample == 512:
                    return "首轮回复。"
                if interrupt_samples:
                    return "打断后的请求。"

            async def close(self):
                pass

        class Detector:
            def reset(self):
                self.frames = []

            def feed(self, samples, _):
                self.frames.append(samples)
                if len(self.frames) == 2:
                    return Interruption("打断一下", tuple(self.frames))

        async def speak(_):
            return "回复。", 24000, bytes(480)

        detector = Detector()
        detector.reset()
        app = create_app(ScriptedTurn, speak, make_interruption=lambda _: detector,
                         make_segmented=lambda _: Segments())
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/call?segments=1&voice_interrupt=1", headers={"Origin": origin}) as call:
                await call.receive_json(timeout=1)
                await call.send_json({"type": "capture", "echoCancellation": True})
                await call.send_bytes(bytes(1024))
                await call.receive_json(timeout=1)
                await call.receive_json(timeout=1)
                await call.receive_bytes(timeout=1)
                await call.send_bytes(bytes(1024))
                await call.send_bytes(bytes(1024))
                self.assertEqual((await call.receive_json(timeout=1))["type"], "reply_interrupted")
                self.assertEqual((await call.receive_json(timeout=1))["text"], "打断后的请求。")
        self.assertEqual(calls, [(True, 0), (False, 0), (True, 1024)])

    async def test_completed_cloud_clarifications_use_llm_with_partial_or_empty_asr(self):
        transcripts = iter(['这是怎么', ''])

        class UncertainTurn(ScriptedTurn):
            def feed(self, samples):
                return [TurnEvent(Decision.CLARIFY, '', 32256, 2016, .49,
                                  lambda: next(transcripts))]

        async def speak(history):
            self.fail('A completed cloud turn called the local canned reply.')

        seen = []

        async def stream_reply(history, emit, *, clarify, observe):
            seen.append((history[-1]['content'], clarify))
            observe('llm_request')
            text, rate, pcm = '你是想问它怎么工作的？', 24000, bytes(480)
            await emit(text, rate, pcm)
            return text, rate, pcm

        app = create_app(UncertainTurn, speak, stream_reply=stream_reply)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url('/')).rstrip('/')
            for expected in ('这是怎么', ''):
                async with client.ws_connect('/call?stream_audio=1', headers={'Origin': origin}) as call:
                    await call.receive_json(timeout=1)
                    await call.send_bytes(bytes(1024))
                    self.assertEqual((await call.receive_json(timeout=1))['text'], expected)
                    self.assertEqual((await call.receive_json(timeout=1))['type'], 'speech_start')
                    await call.receive_bytes(timeout=1)
                    self.assertEqual((await call.receive_json(timeout=1))['type'], 'speech_end')
        self.assertEqual(seen, [('这是怎么', True), ('', True)])

    async def test_streaming_clients_receive_first_pcm_before_reply_completion(self):
        release = asyncio.Event()
        first, second = b'\x01\x00' * 20, b'\x02\x00' * 20

        async def speak(history):
            self.fail('Cloud answers should use streaming synthesis.')

        async def stream_reply(history, emit, *, clarify, observe):
            self.assertEqual(history[-1]['content'], '周五下午')
            await emit('好的。', 24000, first)
            await release.wait()
            await emit('好的。', 24000, second)
            return '好的。', 24000, first + second

        app = create_app(ScriptedTurn, speak, stream_reply=stream_reply)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/call?stream_audio=1', headers={'Origin': origin}) as call:
                await call.receive_json(timeout=1)
                await call.send_bytes(bytes(1024))
                thinking = await call.receive_json(timeout=1)
                start = await call.receive_json(timeout=1)
                self.assertEqual((start['type'], start['reply_id']), ('speech_start', thinking['reply_id']))
                self.assertEqual(await call.receive_bytes(timeout=1), first)
                release.set()
                self.assertEqual(await call.receive_bytes(timeout=1), second)
                self.assertEqual(await call.receive_json(timeout=1),
                                 {'type': 'speech_end', 'reply_id': start['reply_id']})
                await call.send_json({'type': 'played', 'reply_id': start['reply_id']})

    async def test_cloud_transcript_reaches_reply_with_local_fallback(self):
        class Recognizer:
            feed = staticmethod(lambda pcm: None)

            async def finish(self):
                return transcripts.pop(0)

            async def close(self):
                pass

        class CloudTurn(ScriptedTurn):
            def __init__(self, *, asr_audio):
                self.asr_audio = asr_audio

            def feed(self, samples):
                self.asr_audio(samples)
                return super().feed(samples)

        received = []
        transcripts = ['周六上午', None]

        async def speak(history):
            received.append(history[-1]['content'])
            return '好。', 24000, bytes(480)

        app = create_app(CloudTurn, speak, make_recognizer=Recognizer)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url('/')).rstrip('/')
            for expected in ('周六上午', '周五下午'):
                async with client.ws_connect('/call', headers={'Origin': origin}) as call:
                    await call.receive_json(timeout=1)
                    await call.send_bytes(bytes(1024))
                    thinking = await call.receive_json(timeout=1)
                    self.assertEqual((thinking['type'], thinking['text']), ('thinking', expected))
                    self.assertEqual((await call.receive_json(timeout=1))['type'], 'speech')
                    await call.receive_bytes(timeout=1)
            self.assertEqual(received, ['周六上午', '周五下午'])

    async def test_browser_settings_are_validated_before_opening_the_call(self):
        chosen = []

        def make_turn(settings):
            chosen.append(settings)
            return ScriptedTurn()

        async def speak(history):
            return "好", 24000, bytes(480)

        app = create_app(make_turn, speak, call_defaults=CallSettings(), has_semantic=True, has_rnnoise=True)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            config = await client.get("/settings")
            self.assertTrue((await config.json())["semantic"])
            invalid = await client.get("/call?profile=fusion&min_pause_ms=0", headers={"Origin": origin})
            self.assertEqual(invalid.status, 400)
            self.assertFalse(chosen)
            async with client.ws_connect("/call?profile=fusion&denoise=rnnoise&min_rms=.012"
                                         "&min_pause_ms=320&confirmation_ms=960&voice_interrupt=0",
                                         headers={"Origin": origin}) as call:
                self.assertEqual((await call.receive_json())["type"], "ready")
                self.assertEqual(chosen[0].profile, "fusion")
                self.assertEqual(chosen[0].denoise, "rnnoise")
                self.assertEqual(chosen[0].min_rms, .012)
                self.assertEqual(chosen[0].min_pause_ms, 320)
                self.assertEqual(chosen[0].confirmation_ms, 960)
                self.assertFalse(chosen[0].voice_interrupt)

    async def test_audio_produces_pcm_and_disconnect_releases_the_call(self):
        async def speak(history):
            self.assertEqual(history[-1]["content"], "周五下午")
            return "记住了。", 24000, bytes(480)

        app = create_app(ScriptedTurn, speak)
        async with TestClient(TestServer(app)) as client:
            home = await client.get("/")
            self.assertIn("开始通话", await home.text())
            async with client.ws_connect("/call", headers={"Origin": str(client.make_url("/")).rstrip("/")}) as call:
                self.assertEqual((await call.receive_json())["type"], "ready")
                await call.send_bytes(bytes(1024))
                self.assertEqual((await call.receive_json())["type"], "thinking")
                self.assertEqual((await call.receive_json())["type"], "speech")
                self.assertEqual(len(await call.receive_bytes()), 480)
            async with client.ws_connect("/call", headers={"Origin": str(client.make_url("/")).rstrip("/")}) as next_call:
                self.assertEqual((await next_call.receive_json())["type"], "ready")

    async def test_quiet_pcm_is_reported_even_without_a_turn(self):
        class QuietTurn(ScriptedTurn):
            def feed(self, samples):
                return []

        async def speak(history):
            self.fail("Silence should not be treated as a request")

        async with TestClient(TestServer(create_app(QuietTurn, speak))) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/call", headers={"Origin": origin}) as call:
                self.assertEqual((await call.receive_json())["type"], "ready")
                for _ in range(16):
                    await call.send_bytes(bytes(1024))
                self.assertEqual(await call.receive_json(timeout=1), {"type": "input", "rms": 0.0})

    async def test_cancelled_generation_cannot_send_a_late_reply(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()
        release = asyncio.Event()
        histories = []

        async def speak(history):
            histories.append(history)
            if len(histories) == 1:
                started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    cancelled.set()
                    await release.wait()
                return "迟到的答复", 24000, bytes(480)
            return "下一轮答复", 24000, bytes(480)

        async with TestClient(TestServer(create_app(ScriptedTurn, speak))) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/call", headers={"Origin": origin}) as call:
                ready = await call.receive_json(timeout=1)
                self.assertTrue(ready["reply_cancel"])
                await call.send_bytes(bytes(1024))
                first = await call.receive_json(timeout=1)
                self.assertEqual(first["type"], "thinking")
                await asyncio.wait_for(started.wait(), 1)
                try:
                    await call.send_json({"type": "cancel_reply", "reply_id": first["reply_id"]})
                    self.assertEqual(await call.receive_json(timeout=1),
                                     {"type": "reply_cancelled", "reply_id": first["reply_id"]})
                    await asyncio.wait_for(cancelled.wait(), 1)
                    release.set()
                    await call.send_bytes(bytes(1024))
                    second = await call.receive_json(timeout=1)
                    self.assertEqual(second["type"], "thinking")
                    self.assertGreater(second["reply_id"], first["reply_id"])
                    speech = await call.receive_json(timeout=1)
                    self.assertEqual((speech["reply_id"], speech["text"]), (second["reply_id"], "下一轮答复"))
                    await call.receive_bytes(timeout=1)
                    self.assertEqual(histories[1], [{"role": "user", "content": "周五下午"}])
                finally:
                    release.set()

    async def test_only_completed_playback_is_added_to_conversation_history(self):
        histories = []

        async def speak(history):
            histories.append(history)
            return f"答复 {len(histories)}", 24000, bytes(480)

        async def turn(call, blocks):
            for _ in range(blocks):
                await call.send_bytes(bytes(1024))
            thinking = await call.receive_json(timeout=1)
            audio = await call.receive_json(timeout=1)
            await call.receive_bytes(timeout=1)
            self.assertEqual(thinking["reply_id"], audio["reply_id"])
            return audio["reply_id"]

        async with TestClient(TestServer(create_app(ScriptedTurn, speak))) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/call", headers={"Origin": origin}) as call:
                await call.receive_json(timeout=1)
                first = await turn(call, 1)
                await call.send_json({"type": "cancel_reply", "reply_id": first})
                self.assertEqual((await call.receive_json(timeout=1))["type"], "reply_cancelled")
                await call.send_json({"type": "played", "reply_id": first})
                second = await turn(call, 5)
                await call.send_json({"type": "cancel_reply", "reply_id": first})
                await call.send_json({"type": "played", "reply_id": second})
                await turn(call, 5)
                user = {"role": "user", "content": "周五下午"}
                self.assertEqual(histories[1], [user])
                self.assertEqual(histories[2], [user, {"role": "assistant", "content": "答复 2"}, user])

    async def test_call_saves_audio_and_report_on_hangup(self):
        import json
        import tempfile
        import wave

        from voice_demo.call_recording import _capture_segments, _context_alignment

        async def speak(history):
            return "记住了。", 24000, bytes(480)

        with tempfile.TemporaryDirectory() as root:
            app = create_app(ScriptedTurn, speak, recording_dir=Path(root))
            async with TestClient(TestServer(app)) as client:
                origin = str(client.make_url("/")).rstrip("/")
                async with client.ws_connect("/call", headers={"Origin": origin}) as call:
                    self.assertTrue((await call.receive_json())["recording"])
                    await call.send_bytes(bytes(1024))
                    await call.receive_json()
                    reply = await call.receive_json()
                    self.assertEqual(reply["reply_id"], 1)
                    await call.receive_bytes()
                    await call.send_json({"type": "capture_clock", "context_frame": -10, "context_rate": 48000})
                    await call.send_json({"type": "capture_clock", "context_frame": 1536, "context_rate": 48000})
                    for reply_id, frame in ((2, 1650), (1, -1), (1, 1680), (1, 1700)):
                        await call.send_json({"type": "browser_first_pcm", "reply_id": reply_id,
                                              "context_frame": frame, "context_rate": 48000})
                    await call.send_json({"type": "played", "reply_id": 2})
                    await call.send_json({"type": "first_render", "reply_id": 2, "pcm_to_render_ms": 8})
                    await call.send_json({"type": "first_render", "reply_id": 1, "pcm_to_render_ms": -1})
                    await call.send_json({"type": "first_render", "reply_id": 1, "pcm_to_render_ms": 8,
                                          "context_frame": 1888, "context_rate": 48000})
                    await call.send_json({"type": "first_render", "reply_id": 1, "pcm_to_render_ms": 12})
                    await call.send_bytes(bytes(1024))
                    await call.send_json({"type": "capture_clock", "context_frame": 3072, "context_rate": 48000})
                    await call.send_json({"type": "played", "context_frame": 2256, "context_rate": 48000})
                    await call.send_json({"type": "hangup"})
                    await call.receive(timeout=2)
            folder, = Path(root).iterdir()
            with wave.open(str(folder / "microphone.wav")) as audio:
                self.assertEqual(audio.getnframes(), 1024)
                self.assertEqual(audio.getframerate(), 16000)
            self.assertTrue((folder / "assistant-0001.wav").is_file())
            rows = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["settings"]["version"], "v0.3.0-alpha.34")
            acoustic, = [row for row in rows if row["type"] == "smart_turn"]
            self.assertEqual(acoustic["threshold"], .29)
            endpoint = next(row for row in rows if row["type"] == "endpoint")
            decision = next(row for row in rows if row["type"] == "decision")
            self.assertLess(endpoint["id"], decision["id"])
            self.assertEqual(endpoint["sample"], decision["sample"])
            self.assertEqual(decision["text"], "周五下午")
            played, = [row for row in rows if row["type"] == "played"]
            self.assertEqual((played["reply_id"], played["context_frame"], played["context_rate"]),
                             (1, 2256, 48000))
            first_render, = [row for row in rows if row["type"] == "first_render"]
            self.assertEqual(first_render["reply_id"], 1)
            self.assertEqual(first_render["pcm_to_render_ms"], 8)
            self.assertEqual(first_render["context_frame"], 1888)
            browser_pcm, = [row for row in rows if row["type"] == "browser_first_pcm"]
            self.assertEqual((browser_pcm["reply_id"], browser_pcm["context_frame"]), (1, 1680))
            self.assertLess(browser_pcm["id"], first_render["id"])
            anchors = [row for row in rows if row["type"] == "capture_clock"]
            self.assertEqual([(row["context_frame"], row["sample"]) for row in anchors],
                             [(1536, 512), (3072, 1024)])
            self.assertEqual(_context_alignment(played, _capture_segments(rows)), (752, 512, 1024))
            audio_ready = next(row for row in rows if row["type"] == "assistant_audio")
            self.assertGreater(first_render["id"], audio_ready["id"])
            self.assertLess(first_render["id"], played["id"])
            summary = json.loads((folder / "summary.json").read_text())
            self.assertEqual(summary["decisions"], {"answer": 1})
            self.assertEqual(summary["smart_turn"]["predicted_end"], 1)
            self.assertIsNone(summary["smart_turn"]["accuracy"])

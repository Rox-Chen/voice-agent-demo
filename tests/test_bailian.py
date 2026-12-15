import asyncio
import json
import unittest

from aiohttp import ClientSession, WSMsgType, web
from aiohttp.test_utils import TestServer

from voice_demo.bailian import BailianASR, BailianChat, BailianSpeech


class BailianTests(unittest.IsolatedAsyncioTestCase):
    async def test_segment_recovery_distinguishes_timeout_and_acknowledged_empty_final(self):
        from voice_demo.bailian import RecoveringSegmentASR
        from voice_demo.turn import RecoveredTranscript

        received = []
        recovered = []

        async def endpoint(request):
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            async for package in socket:
                task = package.json()["header"]["task_id"]
                await socket.send_json({"header": {"task_id": task, "event": "task-started"}})
                audio = await socket.receive_bytes()
                received.append(audio)
                await socket.receive_json()
                if audio == b"\x01\x00" * 512:
                    await socket.receive()
                    break
                await socket.send_json({"header": {"task_id": task, "event": "task-finished"}})
            return socket

        class Local:
            def feed(self, samples):
                recovered.append(len(samples))
                recovered.append(round(float(samples[0]) * 32768))

            def finish(self):
                return "帮我查一下。"

        app = web.Application()
        app.router.add_get('/asr', endpoint)
        async with TestServer(app) as host, ClientSession() as session:
            cloud = BailianASR(session, str(host.make_url('/asr')), 'test-key', reuse_connection=True,
                               final_timeout=.15)
            asr = RecoveringSegmentASR(cloud, Local)
            try:
                asr.feed_nowait(b"\x01\x00" * 512)
                self.assertEqual(await asr.finish_segment(), RecoveredTranscript("帮我查一下。"))
                asr.feed_nowait(b"\x02\x00" * 512)
                self.assertIsNone(await asr.finish_segment())
            finally:
                await asr.close()
        self.assertEqual(received, [b"\x01\x00" * 512, b"\x02\x00" * 512])
        self.assertEqual(recovered, [512, 1])

    async def test_stalled_cloud_tts_uses_one_local_fallback(self):
        async def tts(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            task_id = (await ws.receive_json())['header']['task_id']
            await ws.send_json({'header': {'event': 'task-started', 'task_id': task_id}})
            await ws.receive_json()
            await ws.receive_json()
            await ws.receive()
            return ws

        async def generate():
            return '方案已经准备好了。'

        async def fallback(text):
            return text, 24000, b'\x01\x00' * 20

        chunks = []

        async def emit(text, rate, pcm):
            chunks.append(pcm)

        app = web.Application()
        app.router.add_get('/tts', tts)
        async with TestServer(app) as host, ClientSession() as session:
            speak = BailianSpeech(session, str(host.make_url('/tts')), 'test-key',
                                  'qwen-audio-3.1-tts-flash', 'longanhuan_v3.1')
            result = await asyncio.wait_for(speak(generate(), emit, fallback=fallback, first_pcm_timeout=.04), 1)
            self.assertEqual((result[0], result[2:], chunks), ('方案已经准备好了。', (b'\x01\x00' * 20,), [b'\x01\x00' * 20]))

    async def test_tts_first_pcm_deadline_covers_upgrade_and_task_start(self):
        for phase in ("upgrade", "task-started", "task-failed", "closed"):
            with self.subTest(phase=phase):
                release = asyncio.Event()
                failed = asyncio.Event()
                emitted, fallbacks, observed = [], [], []

                async def tts(request):
                    if phase == "upgrade":
                        await release.wait()
                        return web.Response(status=503)
                    ws = web.WebSocketResponse()
                    await ws.prepare(request)
                    task = (await ws.receive_json())["header"]["task_id"]
                    if phase == "task-failed":
                        await ws.send_json({"header": {"event": "task-failed", "task_id": task}})
                        failed.set()
                    if phase == "closed":
                        await ws.close()
                        return ws
                    await ws.receive()
                    return ws

                async def generate():
                    if phase == "task-failed":
                        await failed.wait()
                    return "我帮你查一下。"

                async def fallback(text):
                    fallbacks.append(text)
                    return text, 24000, b"\x01\x00"

                async def emit(text, rate, pcm):
                    emitted.append((text, rate, pcm))

                app = web.Application()
                app.router.add_get("/tts", tts)
                async with TestServer(app) as host, ClientSession() as session:
                    speak = BailianSpeech(session, str(host.make_url("/tts")), "test-key", "test-model", "test-voice")
                    try:
                        result = await asyncio.wait_for(speak(generate(), emit, fallback=fallback,
                                                              first_pcm_timeout=.04,
                                                              observe=lambda kind, **fields: observed.append((kind, fields))), .65)
                    except (TimeoutError, RuntimeError) as error:
                        self.fail(f"No local PCM before the startup failure: {error!r}")
                    finally:
                        release.set()
                self.assertEqual(emitted, [result])
                self.assertEqual(fallbacks, ["我帮你查一下。"])
                reason = "cloud_unavailable" if phase in ("task-failed", "closed") else "first_pcm_timeout"
                self.assertIn(("tts_fallback", {"reason": reason}), observed)

    async def test_cloud_failure_after_first_pcm_does_not_restart_with_local_voice(self):
        emitted = []

        async def tts(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            task = (await ws.receive_json())["header"]["task_id"]
            await ws.send_json({"header": {"event": "task-started", "task_id": task}})
            await ws.receive_json()
            await ws.receive_json()
            await ws.send_bytes(b"\x01\x00")
            await ws.send_json({"header": {"event": "task-failed", "task_id": task}})
            return ws

        async def generate():
            return "收到。"

        async def fallback(_):
            self.fail("Fallback after cloud PCM would repeat the reply")

        async def emit(text, rate, pcm):
            emitted.append((text, rate, pcm))

        app = web.Application()
        app.router.add_get("/tts", tts)
        async with TestServer(app) as host, ClientSession() as session:
            speak = BailianSpeech(session, str(host.make_url("/tts")), "test-key", "test-model", "test-voice")
            with self.assertRaisesRegex(RuntimeError, "语音合成任务失败"):
                await speak(generate(), emit, fallback=fallback)
        self.assertEqual(emitted, [("收到。", 24000, b"\x01\x00")])

    async def test_cloud_first_pcm_wins_when_local_speech_is_still_synthesizing(self):
        local_started, local_cancelled = asyncio.Event(), asyncio.Event()
        emitted = []

        async def tts(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            task = (await ws.receive_json())["header"]["task_id"]
            await ws.send_json({"header": {"event": "task-started", "task_id": task}})
            await ws.receive_json()
            await ws.receive_json()
            await local_started.wait()
            try:
                await ws.send_bytes(b"\x01\x00")
                await ws.send_json({"header": {"event": "task-finished", "task_id": task}})
            except ConnectionError:
                pass
            return ws

        async def generate():
            return "收到。"

        async def fallback(_):
            local_started.set()
            try:
                await asyncio.Future()
            finally:
                local_cancelled.set()

        async def emit(text, rate, pcm):
            emitted.append((text, rate, pcm))

        app = web.Application()
        app.router.add_get("/tts", tts)
        async with TestServer(app) as host, ClientSession() as session:
            speak = BailianSpeech(session, str(host.make_url("/tts")), "test-key", "test-model", "test-voice")
            try:
                result = await asyncio.wait_for(speak(generate(), emit, fallback=fallback, first_pcm_timeout=.03), .65)
            except TimeoutError:
                self.fail("Cloud PCM arrived while the local synthesizer was still waiting")
        self.assertTrue(local_started.is_set())
        self.assertTrue(local_cancelled.is_set())
        self.assertEqual(result, ("收到。", 24000, b"\x01\x00"))
        self.assertEqual(emitted, [result])

    async def test_tts_forwards_pcm_before_task_finishes(self):
        chunk_received = asyncio.Event()

        async def tts(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            start = await ws.receive_json()
            self.assertEqual(start['payload']['parameters']['format'], 'pcm')
            task_id = start['header']['task_id']
            await ws.send_json({'header': {'event': 'task-started', 'task_id': task_id}})
            self.assertEqual((await ws.receive_json())['payload']['input']['text'], '收到，我来帮你。')
            self.assertEqual((await ws.receive_json())['header']['action'], 'finish-task')
            await ws.send_bytes(b'\x01\x00' * 20)
            await asyncio.wait_for(chunk_received.wait(), 1)
            await ws.send_bytes(b'\x02\x00' * 20)
            await ws.send_json({'header': {'event': 'task-finished', 'task_id': task_id}})
            return ws

        async def emit(text, rate, chunk):
            self.assertEqual((text, rate), ('收到，我来帮你。', 24000))
            self.assertTrue(chunk)
            chunk_received.set()

        async def generate():
            return '收到，我来帮你。'

        async def fallback(_):
            self.fail("Healthy streaming should use cloud PCM")

        app = web.Application()
        app.router.add_get('/tts', tts)
        async with TestServer(app) as host, ClientSession() as session:
            speak = BailianSpeech(session, str(host.make_url('/tts')), 'test-key',
                                  'qwen-audio-3.1-tts-flash', 'longanhuan_v3.1')
            _, _, pcm = await asyncio.wait_for(speak(generate(), emit, fallback=fallback), 2)
            self.assertEqual(pcm, b'\x01\x00' * 20 + b'\x02\x00' * 20)

    async def test_asr_streams_audio_and_returns_all_final_sentences(self):
        async def asr(request):
            self.assertEqual(request.headers['Authorization'], 'Bearer test-key')
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            start = await ws.receive_json()
            self.assertEqual(start['payload']['parameters']['sample_rate'], 16000)
            self.assertEqual(start['payload']['model'], 'paraformer-realtime-v2')
            task_id = start['header']['task_id']

            async def event(name, **payload):
                await ws.send_json({'header': {'event': name, 'task_id': task_id}, 'payload': payload})

            await event('task-started')
            audio = await ws.receive()
            self.assertEqual((audio.type, audio.data), (WSMsgType.BINARY, b'\x01\x00' * 512))
            received.set()
            self.assertEqual((await ws.receive_json())['header']['action'], 'finish-task')
            for text, final in [('退', False), ('退票。', True), ('帮我查一下。', True)]:
                await event('result-generated', output={'sentence': {'text': text, 'sentence_end': final}})
            await event('task-finished')
            return ws

        app = web.Application()
        app.router.add_get('/asr', asr)
        received = asyncio.Event()
        async with TestServer(app) as host, ClientSession() as session:
            recognizer = BailianASR(session, str(host.make_url('/asr')), 'test-key', model='paraformer-realtime-v2')
            try:
                await asyncio.to_thread(recognizer.feed, b'\x01\x00' * 512)
                await asyncio.wait_for(received.wait(), 1)
                self.assertEqual(await recognizer.finish(), '退票。帮我查一下。')
            finally:
                await recognizer.close()

    async def test_segment_tasks_reuse_one_connection_and_ignore_late_finals(self):
        connections = []
        task_ids = []

        async def asr(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            connections.append(ws)
            async for message in ws:
                start = message.json()
                task_id = start["header"]["task_id"]
                task_ids.append(task_id)

                async def event(name, *, identity=task_id, **payload):
                    await ws.send_json({"header": {"event": name, "task_id": identity}, "payload": payload})

                await event("task-started")
                pcm = await ws.receive_bytes()
                finish = (await ws.receive_json())["header"]
                self.assertEqual((finish["task_id"], finish["action"]), (task_id, "finish-task"))
                if len(task_ids) > 1:
                    await event("result-generated", identity=task_ids[0],
                                output={"sentence": {"text": "过期", "sentence_end": True}})
                await event("result-generated",
                            output={"sentence": {"text": pcm.decode(), "sentence_end": True}})
                await event("task-finished")
            return ws

        app = web.Application()
        app.router.add_get("/asr", asr)
        async with TestServer(app) as host, ClientSession() as session:
            recognizer = BailianASR(session, str(host.make_url("/asr")), "key",
                                    reuse_connection=True, final_timeout=1)
            try:
                for pcm in (b"first!", b"second"):
                    await asyncio.to_thread(recognizer.feed, pcm)
                    self.assertEqual(await recognizer.finish(), pcm.decode())
                self.assertEqual((len(connections), len(set(task_ids))), (1, 2))
            finally:
                await recognizer.close()

    async def test_serial_segment_gets_its_final_budget_after_it_acquires_the_connection(self):
        received, connection_ids = [], []

        async def asr(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            connection_ids.append(ws)
            async for message in ws:
                task = message.json()["header"]["task_id"]
                await ws.send_json({"header": {"task_id": task, "event": "task-started"}})
                pcm = await ws.receive_bytes()
                received.append(pcm)
                finish = (await ws.receive_json())["header"]
                self.assertEqual((finish["task_id"], finish["action"]), (task, "finish-task"))
                if pcm in (b"long-first", b"long-second"):
                    await asyncio.sleep(.50)
                elif pcm != b"next":
                    await asyncio.sleep(.20)
                try:
                    await ws.send_json({"header": {"task_id": task, "event": "result-generated"},
                                        "payload": {"output": {"sentence": {"text": pcm.decode(),
                                                                            "sentence_end": True}}}})
                    await ws.send_json({"header": {"task_id": task, "event": "task-finished"}})
                except ConnectionError:
                    break
            return ws

        app = web.Application()
        app.router.add_get("/asr", asr)
        async with TestServer(app) as host, ClientSession() as session:
            recognizer = BailianASR(session, str(host.make_url("/asr")), "key",
                                    reuse_connection=True, final_timeout=.30)
            try:
                pending = []
                for pcm in (b"first", b"second", b"queued"):
                    recognizer.feed_nowait(pcm)
                    pending.append(recognizer.finish_segment(with_status=True))
                first, second, queued = await asyncio.gather(*pending)
                self.assertEqual((first.text, second.text), ("first", "second"))
                self.assertEqual((queued.text, queued.status), (None, "queue_timeout"))

                recognizer.feed_nowait(b"next")
                self.assertEqual(await recognizer.finish(), "next")
                self.assertEqual(len(connection_ids), 1)
            finally:
                await recognizer.close()

            limited = BailianASR(session, str(host.make_url("/asr")), "key",
                                 reuse_connection=True, final_timeout=.60)
            try:
                limited.feed_nowait(b"long-first")
                preceding = limited.finish_segment(with_status=True)
                limited.feed_nowait(b"long-second")
                following = limited.finish_segment(with_status=True)
                first, second = await asyncio.gather(preceding, following)
                self.assertEqual(first.text, "long-first")
                self.assertEqual((second.text, second.status), (None, "timeout"))
            finally:
                await limited.close()
        self.assertEqual(received, [b"first", b"second", b"next", b"long-first", b"long-second"])

    async def test_retry_replays_unacknowledged_pcm_after_connection_drops(self):
        attempts = []

        async def asr(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            task_id = (await ws.receive_json())["header"]["task_id"]
            await ws.send_json({"header": {"event": "task-started", "task_id": task_id}})
            attempts.append(await ws.receive_bytes())
            if len(attempts) == 1:
                await ws.close()
                return ws
            self.assertEqual((await ws.receive_json())["header"]["action"], "finish-task")
            await ws.send_json({"header": {"event": "result-generated", "task_id": task_id},
                                "payload": {"output": {"sentence": {"text": "保留", "sentence_end": True}}}})
            await ws.send_json({"header": {"event": "task-finished", "task_id": task_id}})
            await ws.receive()
            return ws

        app = web.Application()
        app.router.add_get("/asr", asr)
        async with TestServer(app) as host, ClientSession() as session:
            recognizer = BailianASR(session, str(host.make_url("/asr")), "key",
                                    reuse_connection=True, final_timeout=1)
            try:
                recognizer.feed_nowait(b"original")
                self.assertEqual(await recognizer.finish(), "保留")
                self.assertEqual(attempts, [b"original", b"original"])
            finally:
                await recognizer.close()

    async def test_retry_preserves_segment_after_service_unavailable_at_handshake(self):
        requests = 0
        received = []

        async def asr(request):
            nonlocal requests
            requests += 1
            if requests == 1:
                raise web.HTTPServiceUnavailable()
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            async for message in ws:
                task_id = message.json()["header"]["task_id"]

                async def event(name, **payload):
                    await ws.send_json({"header": {"event": name, "task_id": task_id}, "payload": payload})

                await event("task-started")
                received.append(await ws.receive_bytes())
                self.assertEqual((await ws.receive_json())["header"]["action"], "finish-task")
                await event("result-generated", output={"sentence": {"text": "保留", "sentence_end": True}})
                await event("task-finished")
            return ws

        app = web.Application()
        app.router.add_get("/asr", asr)
        async with TestServer(app) as host, ClientSession() as session:
            recognizer = BailianASR(session, str(host.make_url("/asr")), "key",
                                    reuse_connection=True, final_timeout=.8)
            try:
                recognizer.feed_nowait(b"original")
                self.assertEqual(await recognizer.finish(), "保留")
                recognizer.feed_nowait(b"followup")
                self.assertEqual(await recognizer.finish(), "保留")
            finally:
                await recognizer.close()
        self.assertEqual(requests, 2)
        self.assertEqual(received, [b"original", b"followup"])

    async def test_handshake_retry_is_bounded_and_skips_client_errors(self):
        for exception, expected_attempts in (
            (web.HTTPServiceUnavailable, 2),
            (web.HTTPUnauthorized, 1),
            (web.HTTPTooManyRequests, 1),
        ):
            with self.subTest(status=exception.status_code):
                requests = 0

                async def asr(request):
                    nonlocal requests
                    requests += 1
                    raise exception()

                app = web.Application()
                app.router.add_get("/asr", asr)
                async with TestServer(app) as host, ClientSession() as session:
                    recognizer = BailianASR(session, str(host.make_url("/asr")), "key",
                                            reuse_connection=True, final_timeout=.8)
                    try:
                        recognizer.feed_nowait(b"original")
                        final = await recognizer.finish_segment(with_status=True)
                        self.assertEqual((final.text, final.status), (None, "transport"))
                    finally:
                        await recognizer.close()
                self.assertEqual(requests, expected_attempts)

    async def test_llm_returns_first_spoken_sentence_without_reasoning(self):
        async def chat(request):
            self.assertEqual(request.headers['Authorization'], 'Bearer test-key')
            body = await request.json()
            self.assertTrue(body['stream'])
            self.assertTrue(body['messages'][-1]['content'].endswith('今天聊什么？'))
            response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
            await response.prepare(request)
            for delta in [{'reasoning_content': '内部推演'}, {'content': '我们聊聊旅行吧。'}]:
                event = json.dumps({'choices': [{'delta': delta}]}, ensure_ascii=False)
                await response.write(f'data: {event}\n\n'.encode())
            await finish.wait()
            return response

        app = web.Application()
        app.router.add_post('/chat', chat)
        finish = asyncio.Event()
        async with TestServer(app) as host, ClientSession() as session:
            generate = BailianChat(session, str(host.make_url('/chat')), 'test-key',
                                   'deepseek-r1-distill-qwen-1.5b')
            try:
                text = await asyncio.wait_for(generate([{'role': 'user', 'content': '今天聊什么？'}]), 1)
                self.assertEqual(text, '我们聊聊旅行吧。')
            finally:
                finish.set()

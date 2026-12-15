"""Local WebCall page and one call at a time over the loopback WebSocket."""

import asyncio
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

from . import __version__
from .call_recording import CallRecorder
from .policy import FUSION_PROFILE, Decision
from .settings import CallSettings
from .turn import BLOCK, RATE, RecoveredTranscript, TurnEvent

WEB = Path(__file__).with_name("web")
LOG = logging.getLogger("voice_demo")
ACTIVE = web.AppKey("active", asyncio.Lock)


def _context_clock(control):
    frame, rate = control.get("context_frame"), control.get("context_rate")
    if (type(frame) in (int, float) and 0 <= frame < 2**53
            and type(rate) in (int, float) and 8000 <= rate <= 384000):
        return {"context_frame": frame, "context_rate": rate}
    return {}


async def finalize_endpoint(endpoint, recognizer):
    """Resolve the local and optional cloud finals before admitting an LLM request."""
    asr_details = {}
    route_llm = endpoint.action in {Decision.ANSWER, Decision.CLARIFY}
    if recognizer is not None and route_llm:
        started = asyncio.get_running_loop().time()
        event, cloud_text = await asyncio.gather(
            asyncio.to_thread(endpoint.finalize), recognizer.finish())
        cloud_text = (cloud_text or "").strip()
        asr_details = {
            "asr_source": "bailian" if cloud_text else "local",
            "asr_finalize_ms": round((asyncio.get_running_loop().time() - started) * 1000),
        }
        if cloud_text:
            event = replace(event, action=endpoint.action, text=cloud_text)
    else:
        if recognizer is not None:
            await recognizer.close()
        event = await asyncio.to_thread(endpoint.finalize)
    # A requested clarification can be empty. A normal answer cannot.
    if endpoint.action is Decision.CLARIFY and event.action is Decision.DROP:
        event = replace(event, action=Decision.CLARIFY)
    if event.action is Decision.ANSWER and not event.text.strip():
        event = replace(event, action=Decision.DROP)
    return event, asr_details


def create_app(make_turn, speak, *, recording_dir=None, recording_settings=None,
               call_defaults=None, has_semantic=False, has_rnnoise=False, make_recognizer=None,
               stream_reply=None, make_interruption=None, make_personal_vad=None, make_primary=None,
               make_segmented=None):
    app = web.Application()
    app[ACTIVE] = asyncio.Lock()

    async def home(request):
        return web.FileResponse(WEB / "index.html")

    async def settings(request):
        return web.json_response({"version": f"v{__version__}",
                                  "defaults": asdict(call_defaults or CallSettings()),
                                  "semantic": has_semantic, "rnnoise": has_rnnoise,
                                  "voice_interrupt": make_interruption is not None,
                                  "pvad": make_personal_vad is not None, "skim": make_primary is not None,
                                  "segments": make_segmented is not None})

    def initialize_audio(options, recognizer, skim):
        interruption = make_interruption(options) if make_interruption is not None and options.voice_interrupt else None
        speaker = make_personal_vad(options) if options.pvad else None
        args = (options,) if call_defaults is not None else ()
        audio = {"asr_audio": recognizer.feed} if recognizer is not None else {}
        primary = make_primary(options) if skim else None
        return make_turn(*args, **audio), interruption, speaker, primary

    async def call(request):
        if request.headers.get("Origin") != f"{request.scheme}://{request.host}":
            raise web.HTTPForbidden()
        if request.host.split(':', 1)[0] not in {"127.0.0.1", "localhost"}:
            raise web.HTTPForbidden()
        if app[ACTIVE].locked():
            raise web.HTTPConflict(text="已有通话")
        skim = request.query.get("skim") == "1"
        segmented_requested = request.query.get("segments") == "1"
        try:
            options = (call_defaults or CallSettings()).with_query(
                request.query, has_semantic=has_semantic, has_rnnoise=has_rnnoise,
                has_pvad=make_personal_vad is not None)
        except ValueError as error:
            raise web.HTTPBadRequest(text=str(error)) from error
        if skim and (make_primary is None or options.pvad):
            raise web.HTTPBadRequest(text="SkiM 无声纹试用不可用，或与 pVAD 配置冲突。")
        if segmented_requested and (make_segmented is None or skim or options.pvad):
            raise web.HTTPBadRequest(text="主动分句试用不可用，或与 SkiM、pVAD 配置冲突。")
        if segmented_requested and "profile" in request.query and options.profile != FUSION_PROFILE:
            raise web.HTTPBadRequest(text="主动分句使用融合判停，请关闭其他判停策略。")
        effective_profile = FUSION_PROFILE if segmented_requested else options.profile
        diagnostics = request.query.get("diagnostics") == "1"
        async with app[ACTIVE]:
            recognizer = make_recognizer() if make_recognizer is not None and not segmented_requested else None
            try:
                engine, interruption, speaker, primary = await asyncio.to_thread(
                    initialize_audio, options, recognizer, skim)
            except (ImportError, OSError, ValueError, RuntimeError) as error:
                LOG.exception("Could not initialize the call audio pipeline")
                raise web.HTTPServiceUnavailable(text="音频处理初始化失败。") from error
            socket = web.WebSocketResponse(heartbeat=15, max_msg_size=4096)
            await socket.prepare(request)
            recorder = None
            if recording_dir is not None:
                try:
                    call_recording_settings = dict(recording_settings or {})
                    call_recording_settings.update(asdict(options), profile=effective_profile)
                    call_recording_settings["voice_interrupt"] = interruption is not None
                    call_recording_settings["skim"] = skim
                    call_recording_settings["segments"] = segmented_requested
                    call_recording_settings["version"] = f"v{__version__}"
                    recorder = CallRecorder(recording_dir, call_recording_settings)
                except OSError:
                    LOG.exception("Could not start call recording")
                    await socket.send_json({"type": "error", "message": "无法保存本地录音。"})
                    await socket.close(code=1011, message="无法保存本地录音。".encode())
                    return socket
                LOG.info("Recording call in %s", recorder.folder)
            def observe_segments(kind, **details):
                if recorder is not None:
                    recorder.event(kind, **details)

            segmented = make_segmented(observe_segments, options) if segmented_requested else None
            end_reason = "disconnect"
            history = []
            manual_task = None
            manual_review = None
            manual_review_sequence = 0
            reply_tasks = set()
            reply_tasks_by_id = {}
            uncommitted_users_by_reply = {}
            continuation_users = ()
            reply_sequence = 0
            active_reply_id = None
            playback_reply_id = None
            playback_complete = False
            pending_exchange = None
            first_render_seen = False
            awaiting_browser_pcm = set()
            playback_text = ""
            echo_cancellation = False
            acoustic_tail = 0
            meter_frames = 0
            meter_peak = 0.0
            enrollment_frames = 0
            engine_lock = asyncio.Lock()

            async def finish_enrollment(state, *, reason=None):
                nonlocal speaker
                details = {"reason": reason} if reason is not None else {}
                if recorder is not None:
                    recorder.event("pvad_enrollment", state=state,
                                   input_ms=enrollment_frames * BLOCK * 1000 // RATE, **details)
                if state == "fallback":
                    speaker = None
                await socket.send_json({"type": "pvad_enrollment", "state": state, **details})

            async def reset_engine():
                async with engine_lock:
                    await asyncio.to_thread(engine.reset)

            async def clear_reply(reply_id, *, reset_engine_state=True):
                nonlocal active_reply_id, playback_reply_id, playback_complete, pending_exchange
                nonlocal first_render_seen, playback_text
                if active_reply_id != reply_id:
                    return False
                active_reply_id = None
                playback_reply_id = None
                playback_complete = False
                pending_exchange = None
                first_render_seen = False
                playback_text = ""
                awaiting_browser_pcm.discard(reply_id)
                uncommitted_users_by_reply.pop(reply_id, None)
                if reset_engine_state:
                    await reset_engine()
                return True

            async def clear_failed_reply(reply_id):
                nonlocal acoustic_tail
                audio_sent = playback_reply_id == reply_id
                cleared = await clear_reply(reply_id, reset_engine_state=audio_sent)
                if cleared and audio_sent:
                    acoustic_tail = RATE // 8
                    if interruption is not None:
                        interruption.reset()
                return cleared

            async def stop_reply(reply_id, *, speech=None, reset_engine_state=True):
                nonlocal acoustic_tail
                audio_sent = playback_reply_id == reply_id
                if not await clear_reply(reply_id, reset_engine_state=reset_engine_state):
                    return False
                task = reply_tasks_by_id.get(reply_id)
                if task is not None and task is not asyncio.current_task() and not task.done():
                    task.cancel()
                if interruption is not None:
                    interruption.reset()
                if speech is None and audio_sent:
                    acoustic_tail = RATE // 8
                kind = "reply_interrupted" if speech is not None else "reply_cancelled"
                if recorder is not None:
                    details = ({"text": speech.text, "buffered_ms": len(speech.frames) * BLOCK * 1000 // RATE}
                               if speech is not None else {})
                    recorder.event(kind, reply_id=reply_id, audio_sent=audio_sent, **details)
                try:
                    await socket.send_json({"type": kind, "reply_id": reply_id})
                except ConnectionError:
                    pass
                return True

            async def answer(event, reply_id, submission_source=None, carried_users=()):
                nonlocal active_reply_id, playback_reply_id, playback_complete, pending_exchange
                nonlocal first_render_seen, playback_text

                def observe(kind, **details):
                    if recorder is not None and active_reply_id == reply_id:
                        if kind == "llm_request" and submission_source is not None:
                            details["submission_source"] = submission_source
                        recorder.event(kind, reply_id=reply_id, **details)

                async def emit(text, rate, pcm):
                    nonlocal playback_reply_id, first_render_seen, playback_text
                    if active_reply_id != reply_id or not pcm:
                        return
                    if playback_reply_id != reply_id:
                        playback_reply_id = reply_id
                        playback_text = text
                        first_render_seen = False
                        await socket.send_json({"type": "speech_start", "reply_id": reply_id,
                                                "text": text, "rate": rate})
                        if active_reply_id == reply_id and recorder is not None:
                            recorder.event("first_reply_pcm", reply_id=reply_id)
                            awaiting_browser_pcm.add(reply_id)
                    if active_reply_id == reply_id:
                        await socket.send_bytes(pcm)

                try:
                    exchange = None
                    user = {"role": "user", "content": event.text}
                    messages = [*history, *carried_users, user]
                    streamed = stream_reply is not None and request.query.get("stream_audio") == "1"
                    if stream_reply is not None:
                        text, rate, pcm = await stream_reply(
                            messages, emit if streamed else None,
                            clarify=event.action is Decision.CLARIFY or not event.text, observe=observe)
                    else:
                        if not event.text:
                            messages[-1] = {"role": "user", "content": "（本轮语音已结束，未识别出文字。）"}
                        text, rate, pcm = await speak(messages)
                    if event.text:
                        exchange = (*carried_users, user, {"role": "assistant", "content": text})
                    if active_reply_id != reply_id:
                        return
                    if recorder is not None:
                        recorder.assistant(text, rate, pcm, reply_id=reply_id)
                    pending_exchange = exchange
                    playback_complete = True
                    if streamed:
                        await socket.send_json({"type": "speech_end", "reply_id": reply_id})
                        return
                    playback_reply_id = reply_id
                    playback_text = text
                    first_render_seen = False
                    await socket.send_json({"type": "speech", "rate": rate, "text": text,
                                            "reply_id": reply_id})
                    if active_reply_id == reply_id:
                        if recorder is not None:
                            recorder.event("first_reply_pcm", reply_id=reply_id)
                            if pcm:
                                awaiting_browser_pcm.add(reply_id)
                        await socket.send_bytes(pcm)
                except asyncio.CancelledError:
                    raise
                except ConnectionError:
                    await clear_failed_reply(reply_id)
                    return
                except Exception as error:
                    if not await clear_failed_reply(reply_id):
                        return
                    if recorder is not None:
                        recorder.event("reply_error", reply_id=reply_id, error_type=type(error).__name__)
                    try:
                        await socket.send_json({"type": "error", "message": "回复生成失败，请重试。", "reply_id": reply_id})
                    except ConnectionError:
                        pass

            async def start_answer(event, submission_source=None, supersede_reply_id=None,
                                   supersede_users=()):
                nonlocal reply_sequence, active_reply_id, playback_reply_id, playback_complete
                carried_users = tuple(supersede_users)
                if supersede_reply_id is not None and active_reply_id == supersede_reply_id:
                    await stop_reply(supersede_reply_id)
                if active_reply_id is not None:
                    return False
                reply_sequence += 1
                reply_id = reply_sequence
                active_reply_id = reply_id
                playback_reply_id = None
                playback_complete = False
                if event.text:
                    uncommitted_users_by_reply[reply_id] = (
                        *carried_users, {"role": "user", "content": event.text})
                elif carried_users:
                    uncommitted_users_by_reply[reply_id] = carried_users
                if interruption is not None:
                    interruption.reset()
                try:
                    await socket.send_json({"type": "thinking", "text": event.text, "reply_id": reply_id})
                except ConnectionError:
                    await clear_reply(reply_id)
                    return False
                if active_reply_id != reply_id:
                    return False
                task = asyncio.create_task(answer(event, reply_id, submission_source, carried_users))
                reply_tasks.add(task)
                reply_tasks_by_id[reply_id] = task

                def forget_reply(done):
                    reply_tasks.discard(done)
                    if reply_tasks_by_id.get(reply_id) is done:
                        reply_tasks_by_id.pop(reply_id, None)

                task.add_done_callback(forget_reply)
                return True

            async def send_review(text, *, source=None):
                nonlocal manual_review, manual_review_sequence
                if socket.closed or active_reply_id is not None:
                    return
                response = {"type": "manual_turn", "state": "empty"}
                if text:
                    manual_review_sequence += 1
                    response.update(state="review", review_id=manual_review_sequence, text=text)
                    if source is not None:
                        response["source"] = source
                    manual_review = response
                try:
                    await socket.send_json(response)
                except ConnectionError:
                    manual_review = None

            async def manual_response(pending):
                await send_review(await segmented.complete_manual(pending))

            try:
                await socket.send_json({"type": "ready", "recording": recorder is not None, "reply_cancel": True,
                                        "voice_interrupt": interruption is not None, "pvad_enrollment": speaker is not None,
                                        "skim": skim, "segments": segmented_requested,
                                        "manual_turn": segmented_requested, "profile": effective_profile,
                                        "denoise": options.denoise})
                async for item in socket:
                    if item.type is WSMsgType.TEXT:
                        try:
                            control = json.loads(item.data)
                        except ValueError:
                            await socket.close(code=1003)
                            break
                        if not isinstance(control, dict):
                            await socket.close(code=1003)
                            break
                        if control.get("type") == "hangup":
                            end_reason = "hangup"
                            break
                        if segmented is not None and control.get("type") in (
                                "manual_turn_confirm", "manual_turn_discard"):
                            if manual_review is None:
                                await socket.send_json({"type": "manual_turn", "state": "idle"})
                                continue
                            review_id = control.get("review_id")
                            if type(review_id) is not int or review_id != manual_review["review_id"]:
                                await socket.send_json(manual_review)
                                continue
                            text = manual_review["text"]
                            source = manual_review.get("source")
                            manual_review = None
                            if control["type"] == "manual_turn_discard":
                                segmented.discard_manual_speaker()
                                await socket.send_json({"type": "manual_turn", "state": "discarded"})
                                continue
                            if source != "asr_fallback":
                                segmented.confirm_manual_speaker()
                            if recorder is not None:
                                recorder.event("decision", action=Decision.ANSWER.value, text=text, score=None,
                                               silence_ms=0, reply_id=reply_sequence + 1, llm_routed=True,
                                               submission_source="manual")
                            event = TurnEvent(Decision.ANSWER, text, segmented.last_boundary, 0, None)
                            await start_answer(event, "manual")
                            continue
                        if segmented is not None and control.get("type") in ("manual_turn_start", "manual_turn_submit"):
                            if manual_review is not None:
                                await socket.send_json(manual_review)
                                continue
                            pending = None
                            if active_reply_id is not None or acoustic_tail:
                                state = "busy"
                            elif manual_task is not None and not manual_task.done():
                                state = "finalizing"
                            elif control["type"] == "manual_turn_start":
                                await segmented.begin_manual()
                                state = "recording"
                            elif segmented.manual_active:
                                pending = segmented.seal_manual()
                                state = "finalizing" if pending is not None else "empty"
                            else:
                                state = "idle"
                            await socket.send_json({"type": "manual_turn", "state": state})
                            if pending is not None:
                                manual_task = asyncio.create_task(manual_response(pending))
                                reply_tasks.add(manual_task)
                                manual_task.add_done_callback(reply_tasks.discard)
                            continue
                        if control.get("type") == "capture":
                            settings = {key: control.get(key) for key in (
                                "sampleRate", "channelCount", "echoCancellation",
                                "noiseSuppression", "autoGainControl"
                            )}
                            LOG.info("browser capture settings=%r", settings)
                            echo_cancellation = settings["echoCancellation"] is True
                            if recorder is not None:
                                recorder.event("capture", settings=settings)
                        if control.get("type") == "pvad_skip" and speaker is not None and not speaker.ready:
                            reason = "timeout" if control.get("reason") == "timeout" else "manual"
                            await finish_enrollment("fallback", reason=reason)
                        if control.get("type") == "capture_clock" and recorder is not None:
                            anchor = _context_clock(control)
                            if anchor and recorder.sample:
                                recorder.event("capture_clock", **anchor)
                        if control.get("type") == "gap":
                            if recorder is not None:
                                recorder.event("gap")
                            continuation_users = ()
                            await reset_engine()
                            if segmented is not None:
                                was_manual = segmented.manual_active or manual_review is not None
                                manual_review = None
                                await segmented.reset()
                                if was_manual:
                                    await socket.send_json({"type": "manual_turn", "state": "gap"})
                            if interruption is not None:
                                interruption.reset()
                            if speaker is not None:
                                speaker.reset()
                            if recognizer is not None:
                                await recognizer.close()
                        if control.get("type") == "first_render":
                            reply_id = control.get("reply_id")
                            render_ms = control.get("pcm_to_render_ms")
                            if (recorder is not None and not first_render_seen and type(reply_id) is int
                                    and reply_id == playback_reply_id and type(render_ms) in (int, float)
                                    and 0 <= render_ms < float("inf")):
                                first_render_seen = True
                                recorder.event("first_render", reply_id=reply_id, pcm_to_render_ms=render_ms,
                                               **_context_clock(control))
                        if control.get("type") == "browser_first_pcm" and recorder is not None:
                            reply_id = control.get("reply_id")
                            clock = _context_clock(control)
                            if type(reply_id) is int and reply_id in awaiting_browser_pcm and clock:
                                awaiting_browser_pcm.remove(reply_id)
                                recorder.event("browser_first_pcm", reply_id=reply_id, **clock)
                        if control.get("type") == "cancel_reply":
                            reply_id = control.get("reply_id")
                            if type(reply_id) is int and reply_id == active_reply_id:
                                await stop_reply(reply_id)
                        if control.get("type") == "played":
                            # Older pages acknowledged playback without a reply ID.
                            reply_id = control.get("reply_id", playback_reply_id)
                            if (playback_complete and type(reply_id) is int
                                    and reply_id == playback_reply_id == active_reply_id):
                                if recorder is not None:
                                    recorder.event("played", reply_id=reply_id, **_context_clock(control))
                                if pending_exchange is not None:
                                    history.extend(pending_exchange)
                                    del history[:-8]
                                acoustic_tail = RATE // 8
                                await clear_reply(reply_id)
                        continue
                    if item.type is not WSMsgType.BINARY:
                        continue
                    if len(item.data) != BLOCK * 2:
                        await socket.close(code=1003)
                        break
                    if recorder is not None and (speaker is None or speaker.ready):
                        recorder.audio(item.data)
                    samples = np.frombuffer(item.data, dtype="<i2").astype(np.float32) / 32768
                    meter_frames += 1
                    meter_peak = max(meter_peak, float(np.sqrt(np.mean(samples * samples))))
                    if meter_frames == 16:
                        await socket.send_json({"type": "input", "rms": round(meter_peak, 5)})
                        meter_frames = 0
                        meter_peak = 0.0
                    if speaker is not None:
                        if not speaker.ready:
                            enrollment_frames += 1
                            try:
                                state = await asyncio.to_thread(speaker.enroll, samples)
                            except Exception:
                                LOG.exception("Could not enroll the pVAD speaker")
                                await finish_enrollment("fallback", reason="failed")
                            else:
                                if state == "ready":
                                    await finish_enrollment("ready")
                                elif state == "timeout":
                                    await finish_enrollment("fallback", reason="timeout")
                            continue
                        samples = await asyncio.to_thread(speaker.filter, samples)
                    if primary is not None:
                        try:
                            samples = await asyncio.to_thread(primary.feed, samples)
                        except (RuntimeError, ValueError):
                            LOG.exception("SkiM streaming failed")
                            await socket.send_json({"type": "error", "message": "SkiM 试用音频处理失败。"})
                            await socket.close(code=1011)
                            break
                    frames = (samples,)
                    interrupted = False
                    supersede_reply_id = None
                    supersede_users = ()
                    if active_reply_id is not None:
                        interrupted_id = active_reply_id
                        if playback_reply_id is None:
                            supersede_reply_id = interrupted_id
                            supersede_users = uncommitted_users_by_reply.get(interrupted_id, ())
                        elif not (interruption is not None and echo_cancellation
                                  and playback_reply_id == interrupted_id):
                            if segmented is not None:
                                await segmented.feed(samples, listening=False)
                            continue
                        else:
                            speech = await asyncio.to_thread(interruption.feed, samples, playback_text)
                            if active_reply_id == interrupted_id:
                                if speech is None:
                                    if segmented is not None:
                                        await segmented.feed(samples, listening=False)
                                    continue
                                await stop_reply(interrupted_id, speech=speech)
                                frames = speech.frames
                                interrupted = True
                    if acoustic_tail > 0:
                        acoustic_tail -= BLOCK
                        if segmented is not None:
                            await segmented.feed(samples, listening=False)
                        continue

                    def feed_frames():
                        events = []
                        for frame in frames:
                            events.extend(engine.feed(frame))
                            if events and events[-1].action is not Decision.WAIT:
                                break
                        return events

                    speech_active = False
                    if segmented is None:
                        async with engine_lock:
                            events = await asyncio.to_thread(feed_frames)
                            speech_active = getattr(engine, "speech_active", False)
                    else:
                        was_recording_manually = segmented.manual_active and (manual_task is None or manual_task.done())
                        if interrupted:
                            text = await segmented.feed(samples, listening=manual_review is None,
                                                        interrupt_samples=sum(map(len, frames)))
                        else:
                            text = await segmented.feed(samples, listening=manual_review is None)
                        if isinstance(text, RecoveredTranscript):
                            await send_review(text.text, source="asr_fallback")
                            continue
                        if was_recording_manually and not segmented.manual_active:
                            await socket.send_json({"type": "manual_turn", "state": "expired"})
                        silence_ms = (segmented.received_sample - segmented.last_boundary) * 1000 // RATE
                        events = [TurnEvent(Decision.ANSWER, text, segmented.received_sample,
                                            silence_ms, None, semantic_state="complete")] if text else []
                    if (supersede_reply_id is not None and playback_reply_id is None and speech_active):
                        stopped = active_reply_id is None
                        if active_reply_id == supersede_reply_id:
                            stopped = await stop_reply(supersede_reply_id, reset_engine_state=False)
                        if stopped:
                            continuation_users = tuple(supersede_users)
                        supersede_reply_id = None
                        supersede_users = ()
                    for event in events:
                        LOG.info("turn action=%s sample=%d silence_ms=%d smart_turn=%s",
                                 event.action.value, event.sample, event.silence_ms, event.score)
                        if recorder is not None:
                            if event.action is Decision.WAIT and event.semantic_state is not None:
                                recorder.event("semantic_turn", score=event.semantic_score,
                                               state=event.semantic_state, silence_ms=event.silence_ms)
                            elif event.action is Decision.WAIT and event.score is not None:
                                recorder.event("smart_turn", score=event.score,
                                               threshold=event.audio_threshold, silence_ms=event.silence_ms)
                        if event.action is not Decision.WAIT:
                            if primary is not None:
                                primary.finish_turn()
                            if recorder is not None:
                                recorder.event("endpoint", action=event.action.value, score=event.score,
                                               silence_ms=event.silence_ms,
                                               **({"speaker_end_sample": recorder.sample - segmented.received_sample
                                                   + segmented.last_boundary} if segmented is not None else
                                                  {"vad_end_sample": max(0, recorder.sample -
                                                                         event.silence_ms * RATE // 1000)}),
                                               semantic_score=event.semantic_score,
                                               semantic_state=event.semantic_state)
                            event, asr_details = await finalize_endpoint(event, recognizer)
                            if recorder is not None:
                                if event.action in {Decision.ANSWER, Decision.CLARIFY}:
                                    asr_details.update(reply_id=reply_sequence + 1, llm_routed=True)
                                recorder.event("decision", action=event.action.value, text=event.text,
                                               score=event.score, silence_ms=event.silence_ms, **asr_details)
                            if diagnostics:
                                await socket.send_json({"type": "turn_result", "action": event.action.value,
                                                        "silence_ms": event.silence_ms, "score": event.score,
                                                        "semantic_state": event.semantic_state})
                        if event.action in {Decision.ANSWER, Decision.CLARIFY}:
                            carried_users = continuation_users or supersede_users
                            await start_answer(event, supersede_reply_id=supersede_reply_id,
                                               supersede_users=carried_users)
                            continuation_users = ()
                            break
                        if event.action is Decision.DROP:
                            continuation_users = ()
            finally:
                for task in reply_tasks:
                    task.cancel()
                await asyncio.gather(*reply_tasks, return_exceptions=True)
                try:
                    if recognizer is not None:
                        await recognizer.close()
                    if segmented is not None:
                        await segmented.close()
                    if recorder is not None:
                        if speaker is not None and not speaker.ready:
                            recorder.event("pvad_enrollment", state="incomplete",
                                           input_ms=enrollment_frames * BLOCK * 1000 // RATE)
                        await asyncio.to_thread(recorder.finish, end_reason)
                finally:
                    await socket.close()
            return socket

    app.router.add_get("/", home)
    app.router.add_get("/settings", settings)
    app.router.add_get("/call", call)
    app.router.add_static("/assets", WEB, show_index=False)
    return app

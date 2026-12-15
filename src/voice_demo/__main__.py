import argparse
import json
import logging
import os
import re
import wave
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from aiohttp import ClientSession, ClientTimeout, web

from . import __version__
from .bailian import (ASR_MODEL, CHAT_MODEL, TTS_MODEL, TTS_VOICE, BailianASR, BailianChat,
                      BailianSpeech, RecoveringSegmentASR, bailian_connector)
from .blind_stream import LivePrimaryAudio
from .call_recording import analyze_recording
from .denoise import RNNoiseFilter
from .models import Models
from .policy import DEFAULT_PROFILE, FUSION_PROFILE, FusionPolicy
from .pvad import PersonalVADModel, PersonalVADSession
from .reply import NativeSpeech, Reply
from .semantic import FireRedTurnDetector
from .server import create_app
from .settings import DENOISERS, PROFILES, CallSettings
from .turn import BLOCK, DEFAULT_MIN_RMS, RATE, InterruptDetector, TurnEngine

def replay(make_turn, wav_path):
    engine = make_turn()
    with wave.open(str(wav_path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("回放需要 16 kHz 单声道 PCM16 WAV。")
        while chunk := audio.readframes(BLOCK):
            samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768
            samples = np.pad(samples, (0, BLOCK - samples.size))
            for event in engine.feed(samples):
                event = event.finalize()
                row = dict(action=event.action.value, text=event.text, sample=event.sample,
                           silence_ms=event.silence_ms, score=event.score)
                if event.score is not None:
                    row["threshold"] = event.audio_threshold
                if event.semantic_state is not None:
                    row.update(semantic_score=event.semantic_score, semantic_state=event.semantic_state)
                print(json.dumps(row, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Local Mandarin WebCall")
    parser.add_argument("--version", action="version", version=f"WebCall v{__version__}")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--min-rms", type=float, default=DEFAULT_MIN_RMS)
    sub = parser.add_subparsers(dest="command", required=True)
    live = sub.add_parser("serve")
    live.add_argument("--port", type=int, default=8765)
    live.add_argument("--voice", default="Tingting")
    live.add_argument("--provider", choices=("ollama", "bailian"), default="ollama")
    live.add_argument("--bailian-chat-model", default=CHAT_MODEL)
    live.add_argument("--bailian-asr-model", default=ASR_MODEL,
                      choices=("fun-asr-realtime", "paraformer-realtime-v2"))
    live.add_argument("--bailian-tts-model", default=TTS_MODEL)
    live.add_argument("--bailian-tts-voice", default=TTS_VOICE)
    live.add_argument("--endpoint-deadline-ms", type=int, choices=(1280, 2000), default=2000,
                      help="Cloud fusion silence deadline; 1280 is an experimental replay setting")
    live.add_argument("--ollama-model", default="qwen2.5:1.5b")
    live.add_argument("--echo-reply", action="store_true", help="Repeat recognized text for audio checks")
    live.add_argument("--tts-engine", choices=("auto", "say"), default="auto",
                      help="Use the local native worker when installed, or force say")
    live.add_argument("--recordings-dir", type=Path, default=Path("runs/calls"))
    live.add_argument("--skim-assets", type=Path, help="Optional local config.yaml and 149epoch.pth for private testing")
    live.add_argument("--speaker-segments-model", type=Path, help="Local Nemotron 3 model for opt-in /?segments=1")
    live.add_argument("--speaker-segments-device", choices=("auto", "cpu", "mps"), default="auto",
                      help="Auto uses Apple Metal when the speaker model starts successfully")
    inspect = sub.add_parser("replay")
    inspect.add_argument("wav", type=Path)
    for command in (live, inspect):
        command.add_argument("--profile", choices=PROFILES,
                             help="Defaults to fusion when FireRedChat is installed")
        command.add_argument("--denoise", choices=DENOISERS, default="off")
        command.add_argument("--min-pause-ms", type=int, default=256)
        command.add_argument("--confirmation-ms", type=int, default=900)
    analysis = sub.add_parser("analyze-call", help="Summarize a recorded call")
    analysis.add_argument("folder", type=Path)
    analysis.add_argument("--labels", type=Path, help="JSON object mapping Smart Turn event IDs to true or false")
    analysis.add_argument("--tails", type=Path, help="JSON object mapping reply IDs to WAV tail times in seconds")
    args = parser.parse_args()
    if args.command == "analyze-call":
        try:
            labels = None
            if args.labels is not None:
                raw_labels = json.loads(args.labels.read_text())
                if not isinstance(raw_labels, dict):
                    raise ValueError("标签文件须是 JSON 对象。")
                labels = {int(key): value for key, value in raw_labels.items()}
            tails = None
            if args.tails is not None:
                tails = json.loads(args.tails.read_text())
                if not isinstance(tails, dict):
                    raise ValueError("尾音标注须是以回复编号为键的 JSON 对象。")
            print(json.dumps(analyze_recording(args.folder, labels, tails=tails), ensure_ascii=False, indent=2))
        except (OSError, ValueError, wave.Error) as error:
            parser.exit(1, f"录音分析失败：{error}\n")
        return
    if not 0 < args.min_rms < 1:
        parser.error("--min-rms must be between 0 and 1")
    use_bailian = args.command == "serve" and args.provider == "bailian"
    if use_bailian:
        if args.echo_reply:
            parser.error("百炼通话使用真实生成，不能同时指定 --echo-reply。")
        key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if not key:
            parser.error("百炼通话需要设置 DASHSCOPE_API_KEY。")
        workspace = os.environ.get("DASHSCOPE_WORKSPACE_ID", "").strip()
        if workspace and not re.fullmatch(r"[a-zA-Z0-9-]+", workspace):
            parser.error("DASHSCOPE_WORKSPACE_ID 只能包含字母、数字和连字符。")
        host = f"{workspace}.cn-beijing.maas.aliyuncs.com" if workspace else "dashscope.aliyuncs.com"
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        models = Models(args.models.resolve())
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"模型加载失败：{error}\n先运行 scripts/download-models.sh。\n")

    semantic = None
    semantic_folder = args.models.resolve() / "fireredchat-turn"
    if (args.command == "serve" or args.profile in (None, FUSION_PROFILE)) and semantic_folder.is_dir():
        try:
            semantic = FireRedTurnDetector(semantic_folder)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            logging.warning("FireRedChat 不可用：%s", error)
    has_rnnoise = find_spec("pyrnnoise") is not None and find_spec("scipy") is not None
    personal = None
    pvad_folder = args.models.resolve() / "fireredchat-pvad"
    if args.command == "serve" and PersonalVADModel.installed(pvad_folder):
        try:
            personal = PersonalVADModel(pvad_folder)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            logging.warning("pVAD 不可用：%s", error)
    profile = args.profile or (FUSION_PROFILE if semantic is not None else DEFAULT_PROFILE)
    defaults = CallSettings(profile, args.min_rms, args.denoise,
                            args.min_pause_ms, args.confirmation_ms, voice_interrupt=True)
    try:
        defaults = defaults.with_query({}, has_semantic=semantic is not None, has_rnnoise=has_rnnoise)
    except ValueError as error:
        parser.exit(1, f"{error}\n")

    def make_denoiser(settings):
        return RNNoiseFilter() if settings.denoise == "rnnoise" else None

    def make_turn(settings=defaults, submit_semantic=None, *, asr_audio=None, submit_acoustic=None):
        deadline_ms = (max(args.endpoint_deadline_ms, settings.confirmation_ms) if use_bailian else 2000)
        return TurnEngine(
            models, settings.profile, settings.min_rms, semantic_scorer=semantic,
            submit_semantic=submit_semantic,
            fusion_policy=FusionPolicy(min_pause_ms=settings.min_pause_ms,
                                       confirmation_ms=settings.confirmation_ms, deadline_ms=deadline_ms),
            denoiser=make_denoiser(settings), submit_acoustic=submit_acoustic,
            asr_audio=asr_audio,
            require_acoustic_end=use_bailian,
        )

    if args.command == "replay":
        replay(make_turn, args.wav)
    else:
        separator = None
        if args.skim_assets is not None:
            from .skim_stream import SkiMStream

            try:
                separator = SkiMStream(args.skim_assets / "config.yaml", args.skim_assets / "149epoch.pth")
                separator.feed(np.zeros(BLOCK, dtype=np.float32))
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                parser.exit(1, f"SkiM 试用初始化失败：{error}\n")

        def make_primary(settings):
            stream = copy(separator)
            stream.reset()
            return LivePrimaryAudio(stream, models.vad, settings.min_rms)

        diarizer = None
        if args.speaker_segments_model is not None:
            from .nemotron import NemotronDiarizer

            if not use_bailian or args.bailian_asr_model != ASR_MODEL or semantic is None:
                parser.error("主动分句试用需要百炼 Fun-ASR 和本机 FireRedChat。")
            try:
                diarizer = NemotronDiarizer(args.speaker_segments_model, args.speaker_segments_device)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                parser.exit(1, f"主动分句模型初始化失败：{error}\n")
            logging.info("主动分句模型设备：%s", diarizer.device)

        native_path = args.models.resolve() / "webcall-native-tts"
        native = NativeSpeech(native_path) if args.tts_engine == "auto" and native_path.is_file() else None
        reply = Reply(args.voice, args.ollama_model, args.echo_reply, native=native)
        client = None
        chat = None
        speech = None

        def make_recognizer():
            return BailianASR(client, f"wss://{host}/api-ws/v1/inference", key, model=args.bailian_asr_model)

        def make_segmented(observe, settings):
            from .speaker_segments import SegmentCall

            recognizer = BailianASR(client, f"wss://{host}/api-ws/v1/inference", key,
                                    model=ASR_MODEL, reuse_connection=True, final_timeout=.8)
            return SegmentCall(diarizer.stream(), RecoveringSegmentASR(recognizer, models.asr, observe),
                               semantic, observe, submit_semantic=worker.submit, denoiser=make_denoiser(settings))

        def make_personal_vad(settings):
            return PersonalVADSession(personal, models.vad(), min_rms=settings.min_rms,
                                      threshold=settings.pvad_threshold, hold_ms=settings.pvad_hold_ms)

        async def cloud_reply(history, emit, *, clarify, observe):
            return await speech(chat(history, clarify=clarify, observe=observe), emit, observe=observe,
                                fallback=reply.synthesize_text)

        async def speech_lifetime(app):
            nonlocal client, chat, speech
            try:
                if use_bailian:
                    client = ClientSession(connector=bailian_connector(),
                                           timeout=ClientTimeout(total=None, connect=2))
                    chat = BailianChat(client, f"https://{host}/compatible-mode/v1/chat/completions",
                                       key, args.bailian_chat_model)
                    speech = BailianSpeech(client, f"wss://{host}/api-ws/v1/inference", key,
                                           args.bailian_tts_model, args.bailian_tts_voice)
                await reply.warmup()
                yield
            finally:
                try:
                    await reply.close()
                finally:
                    if client is not None:
                        await client.close()

        recording_settings = {"echo_reply": args.echo_reply, "provider": args.provider}
        if diarizer is not None:
            recording_settings["speaker_segments_device"] = diarizer.device
        if use_bailian:
            recording_settings.update(asr_model=args.bailian_asr_model, chat_model=args.bailian_chat_model,
                                      tts_model=args.bailian_tts_model, tts_voice=args.bailian_tts_voice,
                                      endpoint_deadline_ms=args.endpoint_deadline_ms)
        with (ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn-semantics") as worker,
              ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn-acoustic") as acoustic):
            app = create_app(
                lambda settings, **kwargs: make_turn(settings, worker.submit, submit_acoustic=acoustic.submit,
                                                     **kwargs), reply,
                recording_dir=args.recordings_dir, recording_settings=recording_settings,
                call_defaults=defaults, has_semantic=semantic is not None, has_rnnoise=has_rnnoise,
                make_recognizer=make_recognizer if use_bailian else None,
                stream_reply=cloud_reply if use_bailian else None,
                make_interruption=lambda settings: InterruptDetector(
                    models, settings.min_rms, denoiser=make_denoiser(settings)),
                make_personal_vad=make_personal_vad if personal is not None else None,
                make_primary=make_primary if separator is not None else None,
                make_segmented=make_segmented if diarizer is not None else None,
            )
            app.cleanup_ctx.append(speech_lifetime)
            web.run_app(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()

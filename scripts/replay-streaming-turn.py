"""Replay private audio offline and store a versioned report without audio or text."""

import argparse
import base64
import hashlib
import json
import platform
import subprocess
import sys
import wave
from pathlib import Path
from time import perf_counter

from voice_demo.streaming_replay import (
    Label, RATE, SCORING_PROTOCOL, TurnFusion, chunks, compare_reports, nearest_rank, score_events,
    target_observation, validate_target_audio_availability, validate_target_trace, wait_for_frame,
)

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", "-C", str(cwd), *args], text=True).strip()


class SoulXProcess:
    def __init__(self, args):
        worker = Path(__file__).with_name("soulx-replay-worker.py")
        self.process = subprocess.Popen(
            [str(args.soulx_python.resolve()), "-u", str(worker), str(args.soulx_source.resolve()),
             str(args.soulx_config.resolve()), str(args.paraformer.resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )

    def receive(self):
        response = self.process.stdout.readline()
        if not response:
            raise RuntimeError("SoulX worker stopped; see its diagnostics on stderr")
        return json.loads(response)

    def predict(self, raw):
        self.process.stdin.write(base64.b64encode(raw).decode("ascii") + "\n")
        self.process.stdin.flush()
        return self.receive()

    def close(self):
        # The context is per recording; clean shutdown also works when scoring failed.
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


def load_audio(path):
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected 16 kHz mono PCM16 WAV")
        return source.readframes(source.getnframes())


def model_frames(args, audio, microphone, evidence, releases=None):
    fusion = TurnFusion(require_target=evidence is not None)
    states, decisions, durations = [], [], []
    queue_ms, block_ms, frontend_ms = [], [], []
    models = vad = decoder = None
    if args.mode == "smart" or args.vad == "silero":
        import numpy as np
        from voice_demo.models import Models
        from voice_demo.turn import BLOCK as VAD_BLOCK
        models = Models(args.models)
        vad = models.vad() if args.vad == "silero" else None
    try:
        identity = {}
        if args.mode == "soulx":
            decoder = SoulXProcess(args)
            identity = decoder.receive()
            if identity.get("type") != "ready":
                raise RuntimeError(f"Invalid SoulX handshake: {identity}")
        samples = memoryview(audio).cast("h")
        microphone = memoryview(microphone).cast("h")
        frames = list(chunks(samples))
        if evidence is not None and len(evidence) != len(frames):
            raise ValueError("Provide one target observation per 160 ms block, including the final partial block")
        epoch = perf_counter()
        for index, (sample, frame) in enumerate(frames):
            if args.realtime:
                release = sample if releases is None else releases[index]
                frontend = (release - sample) * 1000 / RATE
                start, queued = wait_for_frame(epoch, release)
            else:
                start = perf_counter()
            if decoder is not None:
                result = decoder.predict(frame.cast("B").tobytes())
            else:
                window = np.asarray(samples[max(0, sample-8*RATE):sample], dtype=np.float32) / 32768
                score = models.smart_score(window)
                rms = np.sqrt(np.mean(np.square(window[-len(frame):])))
                result = {"state": "complete" if score >= args.smart_threshold
                          else "speech" if rms >= .006 else "idle", "score": score}
            duration = (perf_counter() - start) * 1000
            durations.append(round(duration, 2))
            quiet = False
            if vad is not None and len(frame) >= VAD_BLOCK:
                waveform = np.asarray(microphone[sample - len(frame):sample], dtype=np.float32) / 32768
                activity = [vad.score(waveform[i:i + VAD_BLOCK]) for i in
                            range(0, len(frame) - VAD_BLOCK + 1, VAD_BLOCK)]
                quiet = all(score < .5 for score in activity)
            target_score = target_tail = None
            if evidence is not None:
                target_score = evidence[index]["score"]
                target_tail = evidence[index]["tail_sample"]
            target = target_observation(target_score, low=args.target_low_threshold, high=args.target_threshold)
            reason = fusion.feed(result["state"], sample, quiet=quiet, target=target)
            row = dict(sample=sample, elapsed_ms=durations[-1], quiet=quiet,
                       target=target, target_score=target_score, target_tail_sample=target_tail, **result)
            if args.realtime:
                processing = (perf_counter() - start) * 1000
                queue_ms.append(queued)
                block_ms.append(processing)
                row.update(queue_ms=round(queued, 3), processing_ms=round(processing, 3))
                if releases is not None:
                    frontend_ms.append(frontend)
                    row.update(available_sample=release, frontend_delay_ms=round(frontend, 3))
            states.append(row)
            if reason:
                decision = dict(sample=sample, cause=reason)
                if args.realtime:
                    decision["availability_delay_ms"] = frontend + queued + processing
                decisions.append(decision)
        diagnostics = dict(worker=identity, p95_step_ms=nearest_rank(durations, .95))
        if args.realtime:
            diagnostics.update(
                p95_queue_ms=nearest_rank(queue_ms, .95), max_queue_ms=max(queue_ms, default=0.0),
                p95_processing_ms=nearest_rank(block_ms, .95),
                final_queue_ms=queue_ms[-1] if queue_ms else None,
            )
            if releases is not None:
                diagnostics["p95_frontend_ms"] = nearest_rank(frontend_ms, .95)
        return decisions, states, diagnostics
    finally:
        if decoder is not None:
            decoder.close()


def recorded(events_path):
    events = [json.loads(row) for row in events_path.read_text().splitlines() if row]
    requests = [dict(sample=row["sample"], reply_id=row["reply_id"], cause="recorded")
                for row in events if row["type"] == "llm_request"]
    observed = {kind: sum(row["type"] == kind for row in events)
                for kind in ("llm_request", "first_reply_pcm", "first_render")}
    settings = next((row.get("settings", {}) for row in events if row["type"] == "start"), {})
    public_fields = ("profile", "denoise", "pvad", "voice_interrupt")
    return requests, [], dict(observed=observed,
                              settings={key: settings[key] for key in public_fields if key in settings})


def replay_fusion(args, audio):
    import numpy as np
    from voice_demo.models import Models
    from voice_demo.policy import Decision, FusionPolicy
    from voice_demo.semantic import FireRedTurnDetector
    from voice_demo.turn import BLOCK, TurnEngine

    models = Models(args.models)
    semantic = FireRedTurnDetector(args.models / "fireredchat-turn")
    engine = TurnEngine(models, "fusion", semantic_scorer=semantic, fusion_policy=FusionPolicy(),
                        require_acoustic_end=True)
    frames = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768
    decisions = []
    for start in range(0, len(frames) - BLOCK + 1, BLOCK):
        for event in engine.feed(frames[start:start + BLOCK]):
            if event.action in {Decision.ANSWER, Decision.CLARIFY}:
                event.finalize()
                decisions.append(dict(sample=event.sample, cause=event.action.value))
    return decisions, [], {}


def prepare_target_trace(args, audio, commit, audio_sha256):
    import numpy as np
    from voice_demo.pvad import ECAPA_FILES, PersonalVADModel
    from voice_demo.pvad_replay import ReferenceSpan, reference_audio, score_blocks

    spans = [ReferenceSpan(**row) for row in json.loads(args.reference_spans.read_text())]
    reference_path = args.reference_audio or args.input
    reference_pcm = load_audio(reference_path) if args.reference_audio else audio
    reference_mic = np.frombuffer(reference_pcm, dtype="<i2").astype(np.float32) / 32768
    reference = reference_audio(reference_mic, spans)
    ready_sample = spans[-1].end_sample if reference_pcm == audio else 0
    model = PersonalVADModel(args.pvad_model)
    speaker = model.embedding(reference)
    frames = score_blocks(np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768,
                          speaker, model.score, ready_sample=ready_sample, tail_threshold=args.target_threshold)
    model_paths = [Path("pvad.onnx"), *(Path("ecapa") / name for name in ECAPA_FILES)]
    trace = dict(version=args.version, evaluated_commit=commit, audio_sha256=audio_sha256,
                 reference_sha256=digest(reference_path), reference_ready_sample=ready_sample,
                 reference_spans_sha256=digest(args.reference_spans),
                 model_sha256={str(path): digest(args.pvad_model / path) for path in model_paths},
                 tail_threshold=args.target_threshold, frames=frames)
    validate_target_trace(trace, audio_sha256=audio_sha256, sample_count=len(audio) // 2)
    args.output.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(version=args.version, model="pvad", frames=len(frames),
                          reference_ready_sample=ready_sample,
                          scored_frames=sum(item["score"] is not None for item in frames),
                          active_frames=sum(item["tail_sample"] is not None for item in frames))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("recorded", "fusion", "smart", "soulx", "pvad"), required=True)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--target-audio", type=Path)
    parser.add_argument("--target-audio-availability", type=Path,
                        help="Per-block release times required when pacing precomputed target audio")
    parser.add_argument("--target-scores", type=Path)
    parser.add_argument("--target-threshold", type=float, default=.5)
    parser.add_argument("--target-low-threshold", type=float, help="Scores between the thresholds stay unknown")
    parser.add_argument("--smart-threshold", type=float, default=.5)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--baseline", type=Path, help="Compare with a versioned report for the same WAV and labels")
    parser.add_argument("--vad", choices=("silero", "always-active"), default="always-active")
    parser.add_argument("--realtime", action="store_true", help="Pace smart or soulx blocks on the microphone clock")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--version", required=True, help="Evaluated Git tag, or reference tag for recorded logs")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--soulx-source", type=Path)
    parser.add_argument("--soulx-python", type=Path)
    parser.add_argument("--soulx-config", type=Path)
    parser.add_argument("--paraformer", type=Path, help="Local Paraformer checkpoint directory")
    parser.add_argument("--pvad-model", type=Path, default=ROOT / "models" / "fireredchat-pvad")
    parser.add_argument("--reference-spans", type=Path, help="Inspected enrollment intervals in source WAV samples")
    parser.add_argument("--reference-audio", type=Path, help="Earlier, separate enrollment WAV for diagnostic trials")
    args = parser.parse_args()
    if args.mode == "recorded" and not args.events:
        parser.error("recorded mode requires --events")
    if args.mode == "pvad" and not args.reference_spans:
        parser.error("pvad mode requires --reference-spans")
    if args.target_low_threshold is None:
        args.target_low_threshold = args.target_threshold
    target_observation(None, low=args.target_low_threshold, high=args.target_threshold)
    if args.mode == "soulx" and not all((args.soulx_source, args.soulx_python,
                                         args.soulx_config, args.paraformer)):
        parser.error("soulx mode requires --soulx-source, --soulx-python, --soulx-config and --paraformer")
    if args.realtime and args.target_audio and not args.target_audio_availability:
        parser.error("Real-time target audio requires --target-audio-availability")
    if args.target_audio_availability and not (args.realtime and args.target_audio):
        parser.error("Target-audio availability requires --realtime and --target-audio")
    source = git("rev-parse", "HEAD")
    tag = git("rev-parse", "--verify", f"refs/tags/{args.version}^{{commit}}")
    dirty = bool(git("status", "--porcelain"))
    if args.mode != "recorded" and (source != tag or dirty):
        parser.error("Check out the clean evaluated tag before running model replay")
    if args.realtime and args.mode not in {"smart", "soulx"}:
        parser.error("Real-time pacing requires smart or soulx mode")
    if args.mode not in {"smart", "soulx"} and (args.target_audio or args.target_scores):
        parser.error("Target audio and scores are experimental inputs for smart or soulx mode")
    audio = load_audio(args.input)
    audio_sha256 = digest(args.input)
    if args.mode == "pvad":
        prepare_target_trace(args, audio, tag, audio_sha256)
        return
    selected_audio = load_audio(args.target_audio) if args.target_audio else audio
    if len(selected_audio) != len(audio):
        parser.error("Target audio must preserve the complete input timeline and sample count")
    releases = None
    if args.target_audio_availability:
        releases = validate_target_audio_availability(
            json.loads(args.target_audio_availability.read_text()), microphone_sha256=audio_sha256,
            target_sha256=digest(args.target_audio), sample_count=len(audio) // 2)
    labels = [Label(**row) for row in json.loads(args.labels.read_text())] if args.labels else []
    if any(label.end_sample > len(audio) // 2 for label in labels):
        parser.error("A label extends beyond the recording")
    evidence = None
    if args.target_scores:
        source_trace = json.loads(args.target_scores.read_text())
        if isinstance(source_trace, list):
            evidence = [dict(score=score, tail_sample=None) for score in source_trace]
        else:
            evidence = validate_target_trace(source_trace, audio_sha256=audio_sha256, sample_count=len(audio) // 2)
    if args.mode == "recorded":
        results = recorded(args.events)
    elif args.mode == "fusion":
        results = replay_fusion(args, audio)
    else:
        results = model_frames(args, selected_audio, audio, evidence, releases)
    decisions, states, diagnostics = results
    inputs = dict(events=args.events, labels=args.labels,
                  target_audio=args.target_audio, target_scores=args.target_scores,
                  target_audio_availability=args.target_audio_availability)
    if args.mode == "fusion" or (args.mode in {"smart", "soulx"} and args.vad == "silero"):
        inputs["silero"] = args.models / "silero-vad.onnx"
    if args.mode in {"fusion", "smart"}:
        inputs["smart_turn"] = args.models / "smart-turn-v3.2-cpu.onnx"
    if args.mode == "fusion":
        for folder in ("fireredchat-turn", "sherpa-onnx-streaming-zipformer-small-ctc-zh-int8-2025-04-01"):
            inputs.update((str(path.relative_to(args.models)), path)
                          for path in (args.models / folder).iterdir() if path.is_file())
    report = dict(version=args.version, reference_commit=tag,
                  evaluated_commit=None if args.mode == "recorded" else tag, reporter_commit=source,
                  reporter_dirty=dirty, scoring_protocol=SCORING_PROTOCOL,
                  environment=dict(platform=platform.platform(), python=platform.python_version()),
                  model=args.mode, realtime=args.realtime, input_samples=len(audio) // 2,
                  vad="silero" if args.mode == "fusion" else args.vad,
                  thresholds=dict(smart=args.smart_threshold, target=args.target_threshold,
                                  target_low=args.target_low_threshold),
                  input_sha256=dict(audio=audio_sha256, **{key: digest(path) for key, path in inputs.items() if path}),
                  summary=score_events([item["sample"] for item in decisions], labels,
                                       num_samples=len(audio) // 2),
                  decisions=decisions, diagnostics=diagnostics, states=states)
    if args.realtime:
        report["realtime_summary"] = score_events(
            [item["sample"] for item in decisions], labels, num_samples=len(audio) // 2,
            availability_ms={item["sample"]: item["availability_delay_ms"] for item in decisions},
        )
    if args.baseline:
        report["comparison"] = compare_reports(json.loads(args.baseline.read_text()), report, labels=labels)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(version=args.version, model=args.mode, **report["summary"]), ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(f"Replay failed: {error}")

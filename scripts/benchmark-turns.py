"""Replay private call audio locally against alternative end-of-turn policies."""

import argparse
import json
import wave
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from voice_demo.denoise import RNNoiseFilter
from voice_demo.models import Models
from voice_demo.policy import Decision, FusionPolicy
from voice_demo.semantic import FireRedTurnDetector
from voice_demo.turn import BLOCK, BLOCK_MS, RATE, TurnEngine


@dataclass(frozen=True)
class Case:
    name: str
    audio: np.ndarray
    first_sample: int = 0
    tail_sample: int | None = None
    expected_text: str | None = None
    background_only: bool = False


def reframe_case(case, offset_ms):
    if offset_ms == 0:
        return case
    samples = offset_ms * RATE // 1000
    tail = None if case.tail_sample is None else case.tail_sample + samples
    return replace(case, audio=np.pad(case.audio, (samples, 0)), tail_sample=tail)


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"Expected 16 kHz mono PCM16: {path}")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768


def real_cases(folder, labels):
    pcm = read_wav(folder / "microphone.wav")
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    cases = []
    start = 0
    response = None
    for row in events:
        if row["type"] == "decision" and row["action"] == "answer":
            response = row
        elif row["type"] == "assistant_audio" and response is not None:
            index = row["reply_id"]
            tail = labels.get(str(index)) if labels else None
            # Use pre-playback mic audio; append silence, not the old assistant's speech.
            end = row["sample"]
            cases.append(Case(f"call-{index:02}", pcm[start:end], start,
                              round(tail * RATE) if tail is not None else None,
                              response["text"]))
            response = None
        elif row["type"] == "played":
            start = row["sample"] + 4 * BLOCK
    return cases


def synthetic_cases(folder):
    target = "如果明天下雨的话帮我想一个室内活动"
    return [
        Case("synthetic-clean", read_wav(folder / "clean.wav"),
             tail_sample=round(4.70 * RATE), expected_text=target),
        Case("synthetic-mixed", read_wav(folder / "mixed.wav"),
             tail_sample=round(4.70 * RATE), expected_text=target),
        Case("synthetic-background", read_wav(folder / "background.wav"), background_only=True),
    ]


def challenge_cases(folder):
    if not folder:
        return []
    labels = json.loads((folder / "labels.json").read_text())
    return [
        Case(f"challenge-{name}", read_wav(folder / f"{name}.wav"),
             tail_sample=round(row["tail_s"] * RATE),
             expected_text=row["prefix"] + row["suffix"])
        for name, row in labels.items()
    ]


class TimedModels:
    def __init__(self, models):
        self.vad = models.vad
        self.asr = models.asr
        self._score = models.smart_score
        self.durations = []

    def smart_score(self, audio):
        start = perf_counter()
        score = self._score(audio)
        self.durations.append((perf_counter() - start) * 1000)
        return score


class LiveKitModels:
    def __init__(self, models):
        from livekit.local_inference import EOT, EOT_MAX_SAMPLES, EOT_THRESHOLDS

        self.vad = models.vad
        self.asr = models.asr
        self.detector = EOT()
        self.max_samples = EOT_MAX_SAMPLES
        self.threshold = EOT_THRESHOLDS["zh"]
        self.durations = []

    def smart_score(self, audio):
        pcm = np.clip(np.rint(audio[-self.max_samples:] * 32768), -32768, 32767).astype(np.int16)
        start = perf_counter()
        score = self.detector.predict(pcm, turn_samples=len(audio))
        self.durations.append((perf_counter() - start) * 1000)
        return score


class LiveKitDynamic:
    """Use the SDK's local model and dynamic delay on WebCall's Silero frame clock."""

    def __init__(self, threshold, fused):
        from livekit.agents.voice.endpointing import DynamicEndpointing

        self._timing = DynamicEndpointing(min_delay=.30, max_delay=2.5, alpha=.9)
        self._last_silence = None
        self.clock = None
        self.fused = fused
        self.threshold = threshold
        self.settings = replace(FusionPolicy(), audio_threshold=threshold)
        self.transcript_lag_ms = self.settings.transcript_lag_ms
        self.audio_threshold = threshold

    def new_recorded_turn(self, started_at):
        if self._last_silence is not None:
            self._timing.on_start_of_agent_speech(started_at - .01)
            self._timing.on_end_of_agent_speech(started_at)
        self._last_silence = None

    def semantic_state(self, score):
        return self.settings.semantic_state(score) if self.fused else "disabled"

    def choose(self, audio, semantic, silence_ms, **signal):
        now = self.clock()
        if silence_ms == 0 and self._last_silence != 0:
            self._timing.on_start_of_speech(now)
        elif silence_ms == BLOCK_MS and self._last_silence in (0, None):
            if self._last_silence is None:
                self._timing.on_start_of_speech(now - BLOCK_MS / 1000)
            self._timing.on_end_of_speech(now - BLOCK_MS / 1000)
        self._last_silence = silence_ms
        min_pause = round(self._timing.min_delay * 1000)
        if self.fused:
            return replace(self.settings, min_pause_ms=min_pause).choose(
                audio, semantic, silence_ms, **signal)
        if silence_ms >= 2500:
            return Decision.ANSWER
        if silence_ms >= min_pause and audio is not None and audio >= self.threshold:
            return Decision.ANSWER
        return Decision.WAIT


def run_case(case, models, scorer, mode, dynamic=None):
    fused = mode in {"fusion", "fusion-rnnoise", "fusion-livekit"}
    def semantic(text):
        return scorer(text) if fused else .99

    engine = TurnEngine(
        models, "fusion" if fused or dynamic else mode,
        semantic_scorer=semantic if fused or dynamic else None,
        fusion_policy=dynamic,
        denoiser=RNNoiseFilter() if mode == "fusion-rnnoise" else None,
    )
    if dynamic is not None:
        dynamic.clock = lambda: (case.first_sample + engine.sample) / RATE
        dynamic.new_recorded_turn(case.first_sample / RATE)
    padded = np.pad(case.audio, (0, 3 * RATE + (-len(case.audio) % BLOCK)))
    events = []
    final = None
    for i in range(0, len(padded), BLOCK):
        for event in engine.feed(padded[i:i + BLOCK]):
            position = case.first_sample + event.sample
            if event.action is Decision.WAIT:
                if event.score is not None:
                    events.append({"sample": position, "audio": event.score,
                                   "threshold": event.audio_threshold, "pause_ms": event.silence_ms})
                continue
            result = event.finalize()
            record = dict(action=result.action.value, text=result.text,
                          sample=position, audio=result.score, semantic=result.semantic_score,
                          state=result.semantic_state, pause_ms=result.silence_ms,
                          recorded=i < len(case.audio))
            events.append(record)
            if result.action is not Decision.DROP:
                final = record
                break
        if final is not None:
            break
    early = bool(final and case.tail_sample is not None and final["sample"] < case.tail_sample - 1280)
    answer = final is not None and final["action"] == "answer"
    return dict(name=case.name, endpoint=final, events=events, early=early,
                expected=case.expected_text, false_answer=case.background_only and final is not None,
                correct_text=answer and final["text"] == case.expected_text,
                delay_ms=((final["sample"] - case.tail_sample) / 16
                          if final and case.tail_sample is not None else None))


def summarize(rows):
    latency = [row["delay_ms"] for row in rows if row["endpoint"] is not None
               and row["endpoint"]["action"] == "answer" and not row["early"]
               and row["delay_ms"] is not None]
    return dict(
        cases=len(rows),
        answers=sum(row["endpoint"] is not None and row["endpoint"]["action"] == "answer" for row in rows),
        cutoffs=sum(row["early"] for row in rows),
        false_background=sum(row["false_answer"] for row in rows),
        transcript_matches=sum(row["correct_text"] for row in rows),
        median_ms=median(latency) if latency else None,
        p90_ms=float(np.percentile(latency, 90)) if latency else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--call", type=Path, required=True)
    parser.add_argument("--tails", type=Path)
    parser.add_argument("--synthetic", type=Path, default=Path("runs/synthetic"))
    parser.add_argument("--challenges", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", default=[
        "audio-turn", "smart-turn", "livekit-dynamic", "fusion", "fusion-livekit", "fusion-rnnoise",
    ])
    parser.add_argument("--frame-offsets-ms", nargs="+", type=int, metavar="MS",
                        help="Also test each replay with 0–32 ms of leading silence and shifted tail labels")
    args = parser.parse_args()
    offsets = list(dict.fromkeys(args.frame_offsets_ms or []))
    if any(offset < 0 or offset > BLOCK_MS for offset in offsets):
        parser.error(f"--frame-offsets-ms values must be between 0 and {BLOCK_MS}")
    labels = json.loads(args.tails.read_text()) if args.tails else {}
    groups = {
        "real": real_cases(args.call, labels),
        "synthetic": synthetic_cases(args.synthetic),
        "challenges": challenge_cases(args.challenges),
    }
    models = Models(args.models)
    raw_scorer = FireRedTurnDetector(args.models / "fireredchat-turn")
    cached = {}
    semantic_ms = []

    def scorer(text):
        if text not in cached:
            start = perf_counter()
            cached[text] = raw_scorer(text)
            semantic_ms.append((perf_counter() - start) * 1000)
        return cached[text]

    report = {}
    for mode in args.modes:
        is_livekit = mode in {"livekit-dynamic", "fusion-livekit"}
        acoustic = LiveKitModels(models) if is_livekit else TimedModels(models)

        def replay(cases):
            dynamic = LiveKitDynamic(acoustic.threshold, mode == "fusion-livekit") if is_livekit else None
            return [run_case(case, acoustic, scorer, mode, dynamic) for case in cases]

        result, all_rows = {}, []
        for name, cases in groups.items():
            if not cases:
                continue
            rows = replay(cases)
            result[name] = summarize(rows)
            all_rows.extend(rows)
        result["inference_p50_ms"] = median(acoustic.durations) if acoustic.durations else None
        print(mode, result, flush=True)
        report[mode] = dict(result, cases=all_rows)
        if offsets:
            phase = {}
            for offset in offsets:
                phase[offset] = {}
                for name, cases in groups.items():
                    if cases:
                        rows = replay([reframe_case(case, offset) for case in cases])
                        phase[offset][name] = dict(summary=summarize(rows), cases=rows)
                print(mode, f"frame offset {offset} ms",
                      {name: item["summary"] for name, item in phase[offset].items()}, flush=True)
            report[mode]["frame_offsets_ms"] = phase
    report["semantic_inference_p50_ms"] = median(semantic_ms) if semantic_ms else None
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

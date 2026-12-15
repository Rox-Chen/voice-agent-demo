"""Benchmark reference-free SkiM attribution and local Mandarin endpointing offline."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import wave

import numpy as np

from voice_demo.blind_stream import PrimaryTrack, calibrate_stream_block
from voice_demo.policy import Decision, FusionPolicy
from voice_demo.skim_stream import SkiMStream
from voice_demo.streaming_replay import Label, nearest_rank, score_events, wait_for_frame
from voice_demo.turn import BLOCK, DEFAULT_MIN_RMS, RATE, DurationGate, TurnEngine


def blocked_network(event, _args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError("Streaming separation replay uses only local assets")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_pcm(path):
    with wave.open(str(path), "rb") as handle:
        if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"Expected 16 kHz mono PCM16 WAV: {path}")
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float32) / 32768


def replay(audio, separator, models, semantic, *, realtime):
    def engine():
        return TurnEngine(models, "fusion", fusion_policy=FusionPolicy(), semantic_scorer=semantic,
                          require_acoustic_end=True)

    routes = {key: engine() for key in ("raw", "energy", "locked")}
    events = {key: [] for key in routes}
    vads = [models.vad(), models.vad()]
    gates = [DurationGate(), DurationGate()]
    selector = PrimaryTrack()
    waiting = deque()
    separator.reset()
    pending = np.empty((2, 0), dtype=np.float32)
    costs, availability, locks = [], [], []
    separated_samples = 0
    epoch = perf_counter()

    def record(route, samples, released):
        for event in routes[route].feed(samples):
            if event.action in {Decision.ANSWER, Decision.CLARIFY, Decision.DROP}:
                result = event.finalize()
                if route == "locked":
                    selector.finish_turn()
                if result.text:
                    ready = ((perf_counter() - epoch) * RATE if realtime else released)
                    events[route].append(dict(sample=result.sample, action=result.action.value,
                                              available_sample=released,
                                              processing_delay_ms=(ready - result.sample) * 1000 / RATE))

    for start in range(0, len(audio) - BLOCK + 1, BLOCK):
        end = start + BLOCK
        if realtime:
            wait_for_frame(epoch, end)
        block = audio[start:end]
        began = perf_counter()
        pending = np.concatenate((pending, separator.feed(block)), axis=1)
        separator_done = perf_counter()
        separated_ms = (separator_done - began) * 1000
        costs.append(separated_ms)
        record("raw", block, end)
        while pending.shape[1] >= BLOCK:
            tracks, pending = pending[:, :BLOCK], pending[:, BLOCK:]
            separated_samples += BLOCK
            ready_delay = end - separated_samples
            availability.append(((separator_done - epoch) * RATE - separated_samples) * 1000 / RATE
                                if realtime else ready_delay * 1000 / RATE + separated_ms)
            # Match the available microphone block at the same output sample
            # positions. One gain preserves relative level across the two tracks.
            tracks = calibrate_stream_block(audio[separated_samples - BLOCK:separated_samples], tracks)
            rms = np.sqrt(np.mean(tracks ** 2, axis=1))
            activity = tuple(gate.accepts(vad.score(track), level)
                             for track, level, gate, vad in zip(tracks, rms, gates, vads, strict=True))
            if selector.frames < 3:
                activity = tuple(bool(level >= DEFAULT_MIN_RMS) for level in rms)
            was_locked = selector.selected is not None
            locked = selector.update(rms, activity)
            if not was_locked and locked is not None:
                locks.append(dict(sample=separated_samples, available_sample=end, track=locked))
            record("energy", tracks[int(np.argmax(rms))], end)
            waiting.append(tracks)
            if len(waiting) > 2:
                ready = waiting.popleft()
                record("locked", ready[locked] if locked is not None else np.zeros_like(ready[0]), end)

    return dict(events=events, locks=locks, separation_blocks=len(costs),
                separator_compute_p95_ms=nearest_rank(costs, .95),
                separator_ready_p95_ms=nearest_rank(availability, .95))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="+")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--realtime", action="store_true", help="Pace replay blocks at the microphone clock")
    args = parser.parse_args()
    if len({item.stem for item in args.audio}) != len(args.audio):
        parser.error("Use distinct input WAV names")
    sys.addaudithook(blocked_network)
    from voice_demo.models import Models
    from voice_demo.semantic import FireRedTurnDetector

    separator = SkiMStream(args.config, args.checkpoint)
    models = Models(args.models)
    detector = FireRedTurnDetector(args.models / "fireredchat-turn")
    cache = {}

    def semantic(text):
        if text not in cache:
            cache[text] = detector(text)
        return cache[text]

    repo = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    report = dict(version="v0.3.0-alpha.16", replay_head=commit, realtime=args.realtime,
                  checkpoint_sha256=digest(args.checkpoint), config_sha256=digest(args.config), clips=[])
    for path in args.audio:
        audio = read_pcm(path)
        sidecar = path.with_suffix(".wav.labels.json")
        labels = [Label(**item) for item in json.loads(sidecar.read_text())] if sidecar.is_file() else []
        result = replay(audio, separator, models, semantic, realtime=args.realtime)
        result["summary"] = {
            route: score_events([item["sample"] for item in items], labels, num_samples=len(audio),
                                availability_ms={item["sample"]: item["processing_delay_ms"] for item in items})
            for route, items in result["events"].items()
        } if labels else None
        report["clips"].append(dict(input=path.name, audio_sha256=digest(path), samples=len(audio),
                                    labels_sha256=digest(sidecar) if labels else None, **result))
        print(path.name, {route: len(items) for route, items in result["events"].items()},
              "separator ready p95 ms", result["separator_ready_p95_ms"], flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

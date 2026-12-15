"""Run the alpha.17 anonymous-speaker detector on original local PCM."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import wave

import numpy as np

from voice_demo.nemotron import NemotronDiarizer
from voice_demo.speaker_segments import SpeakerSegments
from voice_demo.streaming_replay import BLOCK, RATE, nearest_rank


def deny_network(event, _):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError("The speaker replay is local-only")


def replay(diarizer, path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected 16 kHz mono PCM")
        audio = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768
    stream = diarizer.stream()
    tracker = SpeakerSegments(diarizer.frame_samples)
    events, locks, times = [], [], []
    compute_samples = 0
    for start in range(0, len(audio), BLOCK):
        received = min(start + BLOCK, len(audio))
        begin = perf_counter()
        scores = stream.feed(audio[start:received])
        elapsed = perf_counter() - begin
        if scores:
            times.append(elapsed * 1000)
        compute_samples = max(compute_samples, received) + round(elapsed * RATE)
        for row in scores:
            previous_target = tracker.target
            tail = tracker.update(row)
            if previous_target is None and tracker.target is not None:
                locks.append(dict(onset_sample=tracker.onset, slot=tracker.target, received_sample=received))
            if tail is not None:
                events.append(dict(tail_sample=tail, received_sample=received, available_sample=compute_samples))
    return dict(candidates=events, locks=locks, inference_p95_ms=nearest_rank(times, .95))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sys.addaudithook(deny_network)
    diarizer = NemotronDiarizer(args.model)
    results = []
    for entry in json.loads(args.manifest.read_text()):
        path = Path(entry["input"])
        label, = json.loads(Path(entry["labels"]).read_text())
        result = replay(diarizer, path)
        fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
        results.append(dict(group=entry["group"], file=path.name, audio_sha256=fingerprint,
                            label=label, **result))
        print(path.name, len(result["locks"]), len(result["candidates"]), flush=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

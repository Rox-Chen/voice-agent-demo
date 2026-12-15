"""Score speaker-tail candidates against local annotations."""

import argparse
import hashlib
import json
from pathlib import Path

from voice_demo.diarization_replay import fused_tail_events, speaker_tail_events
from voice_demo.streaming_replay import RATE, Label, nearest_rank, score_events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--absence-ms", type=int, default=300)
    parser.add_argument("--quiet-replay", type=Path, help="Paced raw Smart Turn replay with Silero VAD")
    parser.add_argument("--quiet-veto", action="store_true", help="Defer isolated speaker silence in quiet audio")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.quiet_veto and not args.quiet_replay:
        parser.error("--quiet-veto requires --quiet-replay")
    trial = json.loads(args.trace.read_text())
    with args.input.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != trial["audio_sha256"]:
            parser.error("Expected the same original microphone WAV used to produce the trace")
    labels = [Label(**row) for row in json.loads(args.labels.read_text())] if args.labels else []
    if args.quiet_replay:
        raw_bytes = args.quiet_replay.read_bytes()
        raw = json.loads(raw_bytes)
        if (not trial["realtime"] or not raw["realtime"] or raw["model"] != "smart" or raw["vad"] != "silero"
                or raw["input_samples"] != trial["samples"] or raw["input_sha256"]["audio"] != trial["audio_sha256"]
                or any(key in raw["input_sha256"] for key in ("target_audio", "target_scores"))):
            parser.error("Require paced speaker evidence and a paced raw Smart Turn/Silero trace for the same WAV")
        events = fused_tail_events(trial, raw["decisions"], absence_ms=args.absence_ms,
                                   acoustic_states=raw["states"] if args.quiet_veto else None)
        quiet_identity = hashlib.sha256(raw_bytes).hexdigest()
    else:
        events = speaker_tail_events(trial, absence_ms=args.absence_ms)
        quiet_identity = None
    delays = [(frame["available_sample"] - round((frame["index"] + 1) * trial["diarizer_frame_seconds"] * RATE))
              * 1000 / RATE for frame in trial["frames"]]
    availability = {row["sample"]: (row["available_sample"] - row["sample"]) * 1000 / RATE for row in events}
    summary = score_events([row["sample"] for row in events], labels,
                           num_samples=trial["samples"], availability_ms=availability)
    result = dict(audio_sha256=trial["audio_sha256"], quiet_replay_sha256=quiet_identity,
                  realtime=trial["realtime"], absence_ms=args.absence_ms, quiet_veto=args.quiet_veto,
                  frame_delivery_p50_ms=nearest_rank(delays, .50), frame_delivery_p95_ms=nearest_rank(delays, .95),
                  summary=summary, candidates=events)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

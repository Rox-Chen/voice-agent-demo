"""Prepare and compare a locked FastTurn Mandarin set for SoulX backends."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import wave

import numpy as np

import replay_soulx_local as replay
from voice_demo.streaming_replay import BLOCK, RATE, Label, nearest_rank, score_events


LEAD = 4 * BLOCK
POST = int(3.2 * RATE)
ACTIVITY_WINDOW = int(1.5 * RATE)
PER_LABEL = 4
LABELS = ("complete", "incomplete", "backchannel")


def write_wav(path, audio):
    assert np.max(np.abs(audio)) <= .99
    with wave.open(str(path), "wb") as clip:
        clip.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        clip.writeframes(np.rint(audio * 32768).astype("<i2").tobytes())


def build_mixture(row, beds, sir, vad, previous):
    foreground = row["audio"]
    tail = LEAD + len(foreground)
    post = POST if row["label"] == "complete" else int(1.6 * RATE)
    count = tail + post
    eligible = [bed for bed in beds if bed["id"] != row["id"] and len(bed["audio"]) >= count]
    seed = int(row["sha"][:8], 16)
    if not eligible:
        return None
    first = seed % len(eligible)
    for bed in eligible[first:] + eligible[:first]:
        audio = bed["audio"]
        end_space = len(audio) - count
        for offset in dict.fromkeys((0, end_space // 2, end_space)):
            background = audio[offset:offset + count].copy()
            level = previous["rms"](background[LEAD:tail])
            if level < .006:
                continue
            background *= previous["rms"](foreground) / level * 10 ** (-sir / 20)
            clean = np.pad(foreground, (LEAD, post))
            mixed = clean + background
            scale = min(1., .98 / max(np.max(np.abs(mixed)), np.max(np.abs(background)),
                                      np.max(np.abs(clean))))
            mixed, background, clean = mixed * scale, background * scale, clean * scale
            quiet = previous["silence_runs"](vad, mixed[:tail + ACTIVITY_WINDOW], tail)
            if quiet < RATE // 4:
                return mixed, background, clean, tail, bed, offset, quiet
    return None


def prepare(runs, output):
    from voice_demo.models import Silero, _session

    sys.addaudithook(replay.block_network)
    public = runs / "webcall-fastturn-public"
    previous = runpy.run_path(str(public / "replay.py"))
    rows = previous["source_rows"]()
    used = {row["id"] for row in json.loads((public / "causal.json").read_text())}
    beds = [row for row in rows if row["label"] == "complete"]
    session = _session(runs / "webcall-alpha33-local/models/silero-vad.onnx")
    vad = SimpleNamespace(vad=lambda: Silero(session))
    counts = Counter()
    seen_beds = {label: set() for label in LABELS}
    manifest = []
    output.mkdir(parents=True, exist_ok=True)
    for row in rows:
        label = row["label"]
        shortest = int(.18 * RATE) if label == "backchannel" else RATE // 2
        if row["id"] in used or counts[label] >= PER_LABEL or not shortest <= len(row["audio"]) <= 3 * RATE:
            continue
        sir = -6 if counts[label] % 2 == 0 else 6
        pair = build_mixture(row, [bed for bed in beds if bed["id"] not in seen_beds[label]], sir, vad, previous)
        if pair is None:
            continue
        mixed, background, clean, tail, bed, offset, quiet = pair
        seen_beds[label].add(bed["id"])
        counts[label] += 1
        arms = [("mixed", label, mixed)]
        if label == "complete":
            arms.extend((("clean", label, clean), ("background", "background", background)))
        for condition, expected, audio in arms:
            name = f"{label}-{counts[label]:02d}-{condition}"
            path = output / f"{name}.wav"
            labels = output / f"{name}.labels.json"
            write_wav(path, audio)
            label_bounds = [dict(start_sample=0, end_sample=len(audio),
                                 tail_sample=tail if expected == "complete" else None)]
            labels.write_text(json.dumps(label_bounds) + "\n")
            manifest.append(dict(path=path.name, label=expected, condition=condition,
                                 requested_sir_db=sir, source=row["id"], source_sha256=row["sha"],
                                 background=bed["id"], background_sha256=bed["sha"], background_offset=offset,
                                 boundary_sample=tail, longest_quiet_first_1500_samples=quiet,
                                 audio_sha256=replay.digest(path), labels_sha256=replay.digest(labels)))
    if any(counts[label] != PER_LABEL for label in LABELS):
        raise ValueError(f"Could not select the fixed sample counts: {counts}")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Locked", len(manifest), "conditions", flush=True)


def run(runs, output, limit):
    model = runs / "webcall-soulx-local"
    locked = output / "manifest.json"
    manifest = json.loads(locked.read_text())
    if limit:
        manifest = manifest[:limit]
    cases = []
    for row in manifest:
        path = output / row["path"]
        if (replay.digest(path) != row["audio_sha256"]
                or replay.digest(path.with_suffix(".labels.json")) != row["labels_sha256"]):
            raise ValueError(f"Locked input changed: {path.name}")
        cases.append((row, path))

    with ThreadPoolExecutor(max_workers=1) as pool:
        state, np, torch = replay.build_replay(
            model / "upstream", model / "bundle", model / "bundle/SoulX-Duplug/SoulX-Duplug-0.6B-Bilingual.pth",
            model / "sherpa-onnx-streaming-zipformer-small-ctc-zh-int8-2025-04-01", 4, "mps", asr_pool=pool,
        )
        original = state.model.llm
        mlx_forward = replay.make_mlx_qwen(original, np, torch)
        original_forward = original.forward
        warm = model / "revision-e.M.-6.mixed-revision.mic.wav"
        for forward in (original_forward, mlx_forward):
            original.forward = forward
            replay.run_case(state, np, torch, warm, False)
            state.cascade_asr.settle()
        result = dict(manifest_sha256=replay.digest(locked), cases=[])
        for index, (row, path) in enumerate(cases):
            arms = {"pytorch": original_forward, "mlx": mlx_forward}
            if index % 2:
                arms = dict(reversed(arms.items()))
            output_row = dict(case=row, arms={})
            for name, forward in arms.items():
                original.forward = forward
                output_row["arms"][name] = replay.run_case(state, np, torch, path, True)
                state.cascade_asr.settle()
            result["cases"].append(output_row)
            (output / ("smoke.json" if limit else "results.json")).write_text(json.dumps(result, indent=2) + "\n")
            print(path.name, len(result["cases"]), len(cases), flush=True)


def summarize(result):
    summary = {name: {} for name in ("pytorch", "mlx")}
    for name, arm in summary.items():
        by_group = {}
        for row in result["cases"]:
            case = row["case"]
            group = "clean" if case["condition"] == "clean" else case["label"]
            by_group.setdefault(group, []).append(row["arms"][name])
        for group, rows in by_group.items():
            scores = [row["scoring"]["fusion_commit"] for row in rows]
            events = [[frame["sample"] for frame in row["frames"] if frame["fusion"]] for row in rows]
            clip_scores = [score_events(found, [Label(**label) for label in row["label_bounds"]],
                                        num_samples=row["frames"][-1]["sample"])
                           for row, found in zip(rows, events, strict=True)]
            valid_delays = [
                score["p90_ms"] if score["p90_ms"] is not None and not (score["early"] or score["duplicates"])
                else float("inf") for score in scores
            ]
            arm[group] = {
                "n": len(rows),
                "unique_on_time": sum(delay < float("inf") for delay in valid_delays),
                "within_500_ms": sum(0 <= delay <= 500 for delay in valid_delays),
                "early": sum(score["early"] for score in scores),
                "missed": sum(score["missed"] for score in scores),
                "negative_with_events": sum(score["background_false"] for score in scores),
                "events": sum(map(len, events)),
                "unique_on_time_without_compute": sum(
                    score["p90_ms"] is not None and not (score["early"] or score["duplicates"])
                    for score in clip_scores
                ),
                "p90_ms": nearest_rank(valid_delays, .90),
                "step_p95_ms": nearest_rank([f["step_ms"] for row in rows for f in row["frames"]
                                             if f["state"] != "blank"], .95),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "score"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.mode == "score":
        result = json.loads((args.output / "results.json").read_text())
        locked = args.output / "manifest.json"
        if (replay.digest(locked) != result["manifest_sha256"]
                or json.loads(locked.read_text()) != [row["case"] for row in result["cases"]]):
            raise ValueError("Scoring requires exactly the locked input set")
        print(json.dumps(summarize(result), indent=2))
    elif args.mode == "prepare":
        prepare(args.runs.resolve(), args.output)
    else:
        run(args.runs.resolve(), args.output, args.limit)


if __name__ == "__main__":
    main()

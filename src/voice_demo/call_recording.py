"""Record one loopback call and summarize the received audio and decisions."""

import json
import wave
from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np

from .policy import SMART_TURN_THRESHOLD
from .streaming_replay import nearest_rank
from .turn import BLOCK, RATE


def analyze(events, labels=None):
    labels = {} if labels is None else labels
    decisions = [event for event in events if event["type"] == "decision"]
    checks = [event for event in events if event["type"] == "smart_turn"]
    counts = Counter(event["action"] for event in decisions)
    answers = [event["silence_ms"] for event in decisions if event["action"] == "answer"]
    if set(labels) - {event["id"] for event in checks}:
        raise ValueError("标签包含本通话中不存在的 Smart Turn 事件 ID。")
    if any(type(label) is not bool for label in labels.values()):
        raise ValueError("Smart Turn 标签只能是 true 或 false。")
    outcomes = Counter(
        (event["score"] >= event.get("threshold", SMART_TURN_THRESHOLD), labels[event["id"]])
        for event in checks if event["id"] in labels
    )
    evaluated = sum(outcomes.values())
    return {
        "decisions": dict(counts),
        "answer_silence_median_ms": float(np.median(answers)) if answers else None,
        "audio_gaps": sum(event["type"] == "gap" for event in events),
        "smart_turn": {
            "checks": len(checks),
            "predicted_end": sum(event["score"] >= event.get("threshold", SMART_TURN_THRESHOLD) for event in checks),
            "evaluated": evaluated,
            "accuracy": (outcomes[True, True] + outcomes[False, False]) / evaluated if evaluated else None,
            "correct_end": outcomes[True, True],
            "correct_continue": outcomes[False, False],
            "false_end": outcomes[True, False],
            "missed_end": outcomes[False, True],
        },
    }


def _capture_segments(events):
    segments = []
    current = []
    for event in events:
        if event["type"] == "gap":
            current = []
        elif event["type"] == "capture_clock":
            if current:
                previous = current[-1]
                audio_samples = event["sample"] - previous["sample"]
                context_frames = event["context_frame"] - previous["context_frame"]
                expected_frames = audio_samples * event["context_rate"] / RATE
                if (event["context_rate"] != previous["context_rate"] or audio_samples <= 0
                        or context_frames <= 0 or abs(context_frames - expected_frames) > 1):
                    current = []
            if not current:
                segments.append(current)
            current.append(event)
    return segments


def _context_alignment(event, segments):
    if event is None or "context_frame" not in event or "context_rate" not in event:
        return None
    frame = event["context_frame"]
    for segment in segments:
        if (segment[0]["context_rate"] != event["context_rate"]
                or not segment[0]["context_frame"] <= frame <= segment[-1]["context_frame"]):
            continue
        for before, after in pairwise(segment):
            start, end = before["context_frame"], after["context_frame"]
            if start <= frame <= end:
                portion = (frame - start) / (end - start)
                sample = round(before["sample"] + portion * (after["sample"] - before["sample"]))
                return sample, segment[0]["sample"], segment[-1]["sample"]
    return None


def _tail_to_browser_pcm(event, alignment, tail_sample):
    if tail_sample is None:
        return None, "tail_unlabelled"
    if event is None:
        return None, "browser_receipt_missing"
    if alignment is None:
        return None, "clock_unaligned"
    sample, segment_start, segment_end = alignment
    if not segment_start <= tail_sample <= segment_end:
        return None, "capture_segment_mismatch"
    return round((sample - tail_sample) * 1000 / RATE, 2), "aligned"


def score_browser_holdout(events, labels, *, num_samples):
    """Score each labelled turn against the first automatically initiated request."""
    requests = sorted((event for event in events if event["type"] == "llm_request"
                       and event.get("submission_source") != "manual"),
                      key=lambda event: event["sample"])
    request_samples = [event["sample"] for event in requests]
    receipts = {}
    for event in events:
        if event["type"] == "browser_first_pcm":
            receipts.setdefault(event["reply_id"], event)
    capture_segments = _capture_segments(events)
    rows = []
    previous_end = 0
    for label in sorted(labels, key=lambda row: row.start_sample):
        start, end, tail = label.start_sample, label.end_sample, label.tail_sample
        if not previous_end <= start < end <= num_samples or (tail is not None and not start <= tail < end):
            raise ValueError("Labels must be valid, disjoint regions within the recording")
        previous_end = end
        if tail is None:
            continue
        lower = bisect_left(request_samples, start)
        upper = (bisect_right if end == num_samples else bisect_left)(request_samples, end)
        reply_id = requests[lower]["reply_id"] if lower < upper else None
        if reply_id is None:
            delay, status = None, "llm_request_missing"
        elif request_samples[lower] < tail - 80 * RATE // 1000:
            delay, status = None, "llm_request_early"
        elif request_samples[lower] > tail + 3 * RATE:
            delay, status = None, "llm_request_late"
        else:
            receipt = receipts.get(reply_id)
            delay, status = _tail_to_browser_pcm(receipt, _context_alignment(receipt, capture_segments), tail)
            if delay is not None and delay < 0:
                delay, status = None, "browser_pcm_before_tail"
        rows.append(dict(start_sample=start, end_sample=end, tail_sample=tail, reply_id=reply_id,
                         llm_requests=upper - lower, browser_first_pcm_status=status,
                         tail_to_browser_first_pcm_audio_ms=delay))
    return rows


def browser_holdout_summary(rows):
    statuses = Counter(row["browser_first_pcm_status"] for row in rows)
    delays = [row["tail_to_browser_first_pcm_audio_ms"] for row in rows]
    return dict(turns=len(rows), aligned=statuses["aligned"],
                alignment_rate=statuses["aligned"] / len(rows) if rows else None,
                p90_ms=nearest_rank([float("inf") if delay is None else delay for delay in delays], .9),
                statuses=dict(statuses))


def turn_latency(events, tails, *, duration_s=None):
    """Match reply IDs and manually labeled WAV tails to recorded turn events."""
    turns = []
    first_render_by_reply = {}
    first_pcm_by_reply = {}
    browser_pcm_by_reply = {}
    audio_by_reply = {}
    capture_segments = _capture_segments(events)
    checks = []
    endpoint = None
    pending_reply = None
    for event in events:
        match event["type"]:
            case "smart_turn":
                checks.append(event)
            case "endpoint":
                endpoint = event
            case "gap":
                checks.clear()
                endpoint = None
            case "decision":
                pending_reply = None
                if event["action"] in ("answer", "clarify"):
                    pending_reply = {"checks": checks, "endpoint": endpoint,
                                     "decision": event, "reply_id": event.get("reply_id")}
                    turns.append(pending_reply)
                checks = []
                endpoint = None
            case "assistant_audio":
                audio_by_reply.setdefault(event["reply_id"], event)
                if pending_reply is not None and pending_reply["reply_id"] in (None, event["reply_id"]):
                    pending_reply["reply_id"] = event["reply_id"]
                    pending_reply = None
            case "first_render":
                first_render_by_reply.setdefault(event["reply_id"], event)
            case "first_reply_pcm":
                first_pcm_by_reply.setdefault(event["reply_id"], event)
            case "browser_first_pcm":
                browser_pcm_by_reply.setdefault(event["reply_id"], event)

    if not isinstance(tails, dict):
        raise ValueError("尾音标注须是以回复编号为键的 JSON 对象。")
    reply_ids = {str(turn["reply_id"]) for turn in turns if turn["reply_id"] is not None}
    if tails.keys() - reply_ids:
        raise ValueError("尾音标注包含通话中不存在的回复编号。")
    if duration_s is None:
        duration_s = max((event["sample"] for event in events), default=0) / RATE
    if any(type(tail) not in (int, float) or not 0 <= tail <= duration_s
           for tail in tails.values()):
        raise ValueError("尾音位置须为录音范围内的秒数。")

    def elapsed_ms(before, after):
        return None if before is None or after is None else after["elapsed_ms"] - before["elapsed_ms"]

    def audio_ms(before_sample, after):
        return None if before_sample is None or after is None else round(
            (after["sample"] - before_sample) * 1000 / RATE, 2
        )

    rows = []
    for turn in turns:
        decision, endpoint, reply_id = turn["decision"], turn["endpoint"], turn["reply_id"]
        audio = audio_by_reply.get(reply_id)
        first_render = first_render_by_reply.get(reply_id)
        first_pcm = first_pcm_by_reply.get(reply_id)
        browser_pcm = browser_pcm_by_reply.get(reply_id)
        first_render_sample, segment_start, segment_end = (
            _context_alignment(first_render, capture_segments) or (None, None, None)
        )
        tail_s = tails.get(str(reply_id))
        tail_sample = None if tail_s is None else round(tail_s * RATE)
        browser_alignment = _context_alignment(browser_pcm, capture_segments)
        browser_latency, browser_status = _tail_to_browser_pcm(browser_pcm, browser_alignment, tail_sample)
        checks_after_tail = [check for check in turn["checks"]
                             if tail_sample is not None and check["sample"] >= tail_sample]
        smart = next((check for check in checks_after_tail
                      if check["score"] >= check.get("threshold", SMART_TURN_THRESHOLD)), None)
        rows.append({
            "reply_id": reply_id,
            "decision_event_id": decision["id"],
            "action": decision["action"],
            "tail_s": tail_s,
            "smart_turn_event_id": None if smart is None else smart["id"],
            "smart_turn_checks_after_tail": [
                {"event_id": check["id"], "score": check["score"],
                 "threshold": check.get("threshold", SMART_TURN_THRESHOLD),
                 "tail_to_check_audio_ms": audio_ms(tail_sample, check),
                 "check_to_submit_ms": elapsed_ms(check, decision)}
                for check in checks_after_tail
            ],
            "tail_to_smart_turn_audio_ms": audio_ms(tail_sample, smart),
            "tail_to_endpoint_audio_ms": audio_ms(tail_sample, endpoint),
            "tail_to_submit_audio_ms": audio_ms(tail_sample, decision),
            "smart_turn_to_submit_audio_ms": audio_ms(None if smart is None else smart["sample"], decision),
            "smart_turn_to_submit_ms": elapsed_ms(smart, decision),
            "endpoint_to_submit_ms": elapsed_ms(endpoint, decision),
            "submit_to_audio_ready_ms": elapsed_ms(decision, audio),
            "submit_to_first_pcm_ms": elapsed_ms(decision, first_pcm),
            "browser_first_pcm_sample": browser_alignment[0] if browser_alignment else None,
            "tail_to_browser_first_pcm_audio_ms": browser_latency,
            "browser_first_pcm_status": browser_status,
            "audio_ready_to_first_render_ack_ms": elapsed_ms(first_pcm or audio, first_render),
            "submit_to_first_render_ack_ms": elapsed_ms(decision, first_render),
            "browser_pcm_to_first_render_ms": None if first_render is None else first_render["pcm_to_render_ms"],
            "first_render_sample": first_render_sample,
            "tail_to_first_render_audio_ms": (
                round((first_render_sample - tail_sample) * 1000 / RATE, 2)
                if (first_render_sample is not None and tail_sample is not None
                    and segment_start <= tail_sample <= segment_end) else None
            ),
        })
    return rows


def audio_stats(path: Path):
    def dbfs(value):
        return round(float(20 * np.log10(value)), 1) if value else None

    blocks = []
    total_power = peak = clipped = frames = 0
    with wave.open(str(path), "rb") as audio:
        while pcm := audio.readframes(BLOCK):
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            power = float(np.dot(samples, samples))
            level = float(np.sqrt(power / len(samples)))
            if level:
                blocks.append(level)
            total_power += power
            peak = max(peak, float(np.max(np.abs(samples))))
            clipped += int(np.count_nonzero(np.abs(samples) >= 32767 / 32768))
            frames += len(samples)
        return {
            "duration_s": round(frames / audio.getframerate(), 3),
            "rms_dbfs": dbfs((total_power / frames) ** .5) if frames else None,
            "peak_dbfs": dbfs(peak),
            "nonzero_frame_rms_p10_dbfs": dbfs(np.percentile(blocks, 10)) if blocks else None,
            "near_clip_samples": clipped,
        }


def analyze_recording(folder: Path, labels=None, *, tails=None):
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    report = {"audio": audio_stats(folder / "microphone.wav"), **analyze(events, labels)}
    if tails is not None:
        # The legacy audio summary rounds duration to milliseconds.
        report["turn_latency"] = turn_latency(events, tails, duration_s=report["audio"]["duration_s"] + .0005)
    return report


class CallRecorder:
    def __init__(self, root: Path, settings=None):
        started = datetime.now(timezone.utc)
        self.folder = root / f"{started:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
        self.folder.mkdir(parents=True, mode=0o700)
        self.started = monotonic()
        self.sample = 0
        self.event_id = 0
        self.replies = 0
        with ExitStack() as stack:
            self.log = stack.enter_context((self.folder / "events.jsonl").open("w", encoding="utf8"))
            self.microphone = stack.enter_context(wave.open(str(self.folder / "microphone.wav"), "wb"))
            self.microphone.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            self.event("start", started_at=started.isoformat(), settings=settings)
            self.files = stack.pop_all()

    def event(self, name, **fields):
        self.event_id += 1
        row = dict(type=name, id=self.event_id, sample=self.sample,
                   wav_time_s=round(self.sample / RATE, 3),
                   elapsed_ms=round((monotonic() - self.started) * 1000), **fields)
        self.log.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.log.flush()

    def audio(self, pcm):
        self.microphone.writeframesraw(pcm)
        self.sample += len(pcm) // 2

    def assistant(self, text, rate, pcm, *, reply_id=None):
        if reply_id is None:
            reply_id = self.replies + 1
        self.replies = max(self.replies, reply_id)
        filename = f"assistant-{reply_id:04d}.wav"
        with wave.open(str(self.folder / filename), "wb") as audio:
            audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            audio.writeframes(pcm)
        self.event("assistant_audio", text=text, file=filename, reply_id=reply_id)
        return reply_id

    def finish(self, reason):
        try:
            self.event("end", reason=reason)
        finally:
            self.files.close()
        report = analyze_recording(self.folder)
        (self.folder / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

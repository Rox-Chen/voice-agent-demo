"""Split archived reply latency without reading audio or exporting transcripts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from voice_demo.call_recording import _capture_segments
from voice_demo.streaming_replay import nearest_rank
from voice_demo.turn import BLOCK, RATE


STAGES = {
    "request_to_first_text_ms": ("llm_request", "llm_first_text"),
    "request_to_complete_text_ms": ("llm_request", "llm_done"),
    "first_text_to_complete_text_ms": ("llm_first_text", "llm_done"),
    "request_to_tts_ready_ms": ("llm_request", "tts_ready"),
    "complete_text_to_tts_submit_ms": ("llm_done", "tts_submit"),
    "complete_text_to_server_pcm_ms": ("llm_done", "first_reply_pcm"),
    "tts_submit_to_server_pcm_ms": ("tts_submit", "first_reply_pcm"),
    "request_to_server_pcm_ms": ("llm_request", "first_reply_pcm"),
    "server_pcm_to_ack_ms": ("first_reply_pcm", "browser_first_pcm"),
    "request_to_ack_ms": ("llm_request", "browser_first_pcm"),
}
EVENTS = {name for pair in STAGES.values() for name in pair} | {"first_render", "tts_local_start", "tts_fallback"}
RECEIPT_BOUNDS = ("request_to_browser_pcm_lower_ms", "request_to_browser_pcm_upper_ms",
                  "server_pcm_to_browser_pcm_lower_ms", "server_pcm_to_browser_pcm_upper_ms")
DETAILS = ("browser_pcm_to_render_ms", "ack_return_floor_ms", "local_start_to_server_pcm_ms", *RECEIPT_BOUNDS)


def stage(reply, start, stop):
    before = reply.get(start, {}).get("elapsed_ms")
    after = reply.get(stop, {}).get("elapsed_ms")
    if before is not None and after is not None and after >= before:
        return after - before
    return None


def ack_return_floor(pcm, ack, segments):
    """Use same-clock capture anchors to bound the return path with a block of slack."""
    if pcm is None or ack is None or "context_frame" not in ack or "context_rate" not in ack:
        return None
    frame, rate = ack["context_frame"], ack["context_rate"]
    for anchors in segments:
        if (len(anchors) < 2 or anchors[0]["context_rate"] != rate
                or not anchors[0]["context_frame"] <= frame <= anchors[-1]["context_frame"]):
            continue
        # An anchor cannot arrive before its browser audio frame exists. The
        # tightest anchor caps the server/browser offset on this capture segment.
        offset_cap = min(a["elapsed_ms"] - 1000 * a["context_frame"] / rate for a in anchors)
        slack = BLOCK * 1000 / RATE
        browser_time_cap = 1000 * frame / rate + offset_cap + slack
        if browser_time_cap < pcm["elapsed_ms"]:
            return None
        return round(max(0, ack["elapsed_ms"] - browser_time_cap), 2)
    return None


def browser_receipt_bounds(replies, segments):
    """Bound one-way arrival using events on the same continuous capture clock."""
    observations = defaultdict(list)
    for reply_id, reply in replies.items():
        request = reply.get("llm_request", {}).get("elapsed_ms")
        sent = reply.get("first_reply_pcm", {}).get("elapsed_ms")
        ack = reply.get("browser_first_pcm", {})
        returned = ack.get("elapsed_ms")
        frame, rate = ack.get("context_frame"), ack.get("context_rate")
        if request is None or sent is None or returned is None or not request <= sent <= returned:
            continue
        attached = [index for index, anchors in enumerate(segments)
                    if len(anchors) >= 2 and frame is not None and rate == anchors[0]["context_rate"]
                    and anchors[0]["context_frame"] <= frame <= anchors[-1]["context_frame"]]
        if len(attached) == 1:
            observations[attached[0]].append((reply_id, request, sent, returned, 1000 * frame / rate))

    bounds = {}
    slack = BLOCK * 1000 / RATE
    for index, rows in observations.items():
        # Server send precedes browser receipt. Both capture and receipt
        # precede the server reading their browser-side timestamps.
        lower_offset = max(sent - browser for _, _, sent, _, browser in rows)
        upper_offset = min(min(returned - browser for _, _, _, returned, browser in rows),
                           min(anchor["elapsed_ms"] - 1000 * anchor["context_frame"] / anchor["context_rate"]
                               for anchor in segments[index]))
        if lower_offset > upper_offset + slack:
            continue
        for reply_id, request, sent, returned, browser in rows:
            lower = max(sent, browser + lower_offset - slack)
            upper = min(returned, browser + upper_offset + slack)
            values = (lower - request, upper - request, lower - sent, upper - sent)
            bounds[reply_id] = dict(zip(RECEIPT_BOUNDS, (round(value, 2) for value in values)))
    return bounds


def analyze_call(events):
    settings = next((event.get("settings") for event in events if event["type"] == "start"), None) or {}
    fields = ("version", "profile", "provider", "chat_model", "tts_model", "denoise", "speaker_segments_device")
    visible = {name: settings[name] for name in fields if isinstance(settings.get(name), str)}
    by_reply = defaultdict(dict)
    for event in events:
        if event["type"] in EVENTS and type(event.get("reply_id")) is int:
            by_reply[event["reply_id"]].setdefault(event["type"], event)
    segments = _capture_segments(events)
    bounds = browser_receipt_bounds(by_reply, segments)
    rows = []
    for reply_id, reply in sorted(by_reply.items()):
        if "llm_request" not in reply:
            continue
        row = {name: stage(reply, *pair) for name, pair in STAGES.items()}
        row.update(tts_source=None, local_start_to_server_pcm_ms=None)
        if "first_reply_pcm" in reply:
            if "tts_fallback" in reply:
                row.update(tts_source="local", tts_submit_to_server_pcm_ms=None,
                           local_start_to_server_pcm_ms=stage(reply, "tts_local_start", "first_reply_pcm"))
            elif "tts_submit" in reply:
                row["tts_source"] = "cloud"
        row.update(reply_id=reply_id, browser_pcm_to_render_ms=reply.get("first_render", {}).get("pcm_to_render_ms"),
                   ack_return_floor_ms=ack_return_floor(reply.get("first_reply_pcm"),
                                                       reply.get("browser_first_pcm"), segments))
        row.update(bounds.get(reply_id, dict.fromkeys(RECEIPT_BOUNDS)))
        rows.append(row)
    return dict(settings=visible, replies=rows)


def summarize(rows):
    output = {}
    for name in (*STAGES, *DETAILS):
        values = [row[name] for row in rows if row[name] is not None]
        output[name] = dict(n=len(values), median_ms=median(values) if values else None,
                            p90_ms=nearest_rank(values, .90), max_ms=max(values) if values else None)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calls = []
    for folder in args.call:
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines() if line]
        calls.append(dict(call=folder.name, **analyze_call(events)))
    rows = [row for call in calls for row in call["replies"]]
    args.output.write_text(json.dumps(dict(calls=calls, requests=len(rows), stages=summarize(rows)),
                                      ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

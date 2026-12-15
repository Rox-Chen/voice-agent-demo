"""Score a local corpus against browser PCM receipts and recorded voice controls."""

import argparse
from collections import Counter
import hashlib
import json
import wave
from pathlib import Path

from voice_demo.call_recording import browser_holdout_summary, score_browser_holdout
from voice_demo.streaming_replay import Label, RATE, score_events


SPEECH_GROUPS = {"near", "soft", "background_after_tail", "overlap"}
BACKGROUND_GROUPS = {"background_open", "background_locked", "background_playback"}
CONTROL_GROUPS = ("barge_in", "voice_hangup")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_labels(document, audio_sha256, num_samples):
    bound = isinstance(document, dict)
    if bound:
        if document.get("schema") != "webcall-labels-v1" or document.get("audio_sha256") != audio_sha256:
            raise ValueError("Label schema or recording hash does not match this WAV")
        document = document.get("regions")
    if not isinstance(document, list):
        raise ValueError("Expected a list of annotated regions")
    labels = []
    groups = {}
    for row in document:
        if not isinstance(row, dict):
            raise ValueError("Expected an annotated region object")
        group = row.get("group")
        label = Label(**{k: v for k, v in row.items() if k != "group"})
        if (type(label.start_sample) is not int or type(label.end_sample) is not int
                or (label.tail_sample is not None and type(label.tail_sample) is not int)):
            raise ValueError("Annotation samples must be integers")
        if bound or group is not None:
            valid_groups = BACKGROUND_GROUPS if label.tail_sample is None else SPEECH_GROUPS.union(CONTROL_GROUPS)
            if not isinstance(group, str) or group not in valid_groups:
                raise ValueError("Annotation group does not match the presence of a speaker tail")
            groups[label.start_sample, label.end_sample] = group
        labels.append(label)
    labels.sort(key=lambda label: label.start_sample)
    previous_end = 0
    for label in labels:
        start, end, tail = label.start_sample, label.end_sample, label.tail_sample
        if not previous_end <= start < end <= num_samples or (tail is not None and not start <= tail < end):
            raise ValueError("Labels must be valid, disjoint regions within the recording")
        previous_end = end
    return labels, groups


def in_region(sample, region, num_samples):
    return region.start_sample <= sample < region.end_sample or sample == region.end_sample == num_samples


def score_controls(events, labels, groups, num_samples):
    action_samples = {
        "barge_in": sorted(event["sample"] for event in events
                           if event["type"] == "reply_interrupted" and event.get("audio_sent") is True),
        "voice_hangup": sorted(event["sample"] for event in events
                               if event["type"] == "end" and event.get("reason") == "voice_hangup"),
    }
    rows = []
    for label in labels:
        start, end, tail = label.start_sample, label.end_sample, label.tail_sample
        group = groups.get((start, end))
        for action, samples in action_samples.items():
            expected = group == action
            background = group == "background_playback" if action == "barge_in" else group in BACKGROUND_GROUPS
            if not (expected or background):
                continue
            matches = [sample for sample in samples if in_region(sample, label, num_samples)]
            first = matches[0] if matches else None
            delay = None
            if background:
                status = "false_trigger" if matches else "clear"
            elif first is None:
                status = "missing"
            elif action == "voice_hangup" and first < tail:
                status = "early"
            else:
                status = "confirmed"
                origin = start if action == "barge_in" else tail
                delay = round((first - origin) * 1000 / RATE, 2)
            rows.append(dict(action=action, group=group, start_sample=start, end_sample=end, tail_sample=tail,
                             event_samples=matches, status=status, delay_audio_ms=delay))
    return rows


def summarize(calls):
    groups = Counter()
    submission = Counter()
    for call in calls:
        groups.update(call["groups"])
        submission.update({key: value for key, value in call["submission"].items() if key != "p90_ms"})
    controls = {action: Counter() for action in CONTROL_GROUPS}
    for call in calls:
        for row in call["controls"]:
            controls[row["action"]][row["status"]] += 1
    return dict(summary=browser_holdout_summary([row for call in calls for row in call["turns"]]),
                groups=dict(groups), submission=dict(submission), controls=controls)


def latency_thresholds(version, summary, groups):
    if (version == "unknown" or summary["turns"] < 60
            or any(groups.get(group, 0) < 15 for group in SPEECH_GROUPS)):
        return "insufficient_data"
    if summary["p90_ms"] is None or summary["p90_ms"] > 1500 or summary["alignment_rate"] < .95:
        return "unmet"
    return "met"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call", action="append", nargs=2, required=True, metavar=("FOLDER", "REGIONS"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    calls = []
    seen_audio = set()
    try:
        for call_path, labels_path in args.call:
            folder, labels_path = Path(call_path), Path(labels_path)
            audio_path, event_path = folder / "microphone.wav", folder / "events.jsonl"
            audio_sha256 = digest(audio_path)
            if audio_sha256 in seen_audio:
                raise ValueError("A microphone recording was supplied twice")
            seen_audio.add(audio_sha256)
            with wave.open(str(audio_path), "rb") as audio:
                if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 1, 2):
                    raise ValueError("Expected 16 kHz mono PCM16 recording")
                num_samples = audio.getnframes()
            labels, groups = read_labels(json.loads(labels_path.read_text()), audio_sha256, num_samples)
            events = [json.loads(line) for line in event_path.read_text().splitlines() if line]
            control_labels = [label for label in labels if groups.get((label.start_sample, label.end_sample)) in CONTROL_GROUPS]
            turn_labels = [label for label in labels if label not in control_labels]
            turns = score_browser_holdout(events, turn_labels, num_samples=num_samples)
            for turn in turns:
                group = groups.get((turn["start_sample"], turn["end_sample"]))
                if group is not None:
                    turn["group"] = group
            settings = next((event.get("settings") for event in events if event["type"] == "start"), None)
            version = settings.get("version") if isinstance(settings, dict) else None
            samples = [event["sample"] for event in events if event["type"] == "llm_request"
                       and event.get("submission_source") != "manual"
                       and not any(in_region(event["sample"], label, num_samples) for label in control_labels)]
            end_reason = next((event.get("reason") for event in reversed(events) if event["type"] == "end"), None)
            calls.append(dict(audio_sha256=audio_sha256, events_sha256=digest(event_path),
                              labels_sha256=digest(labels_path), turns=turns, groups=dict(Counter(groups.values())),
                              recorded_version=version if isinstance(version, str) else None,
                              end_reason=end_reason, controls=score_controls(events, labels, groups, num_samples),
                              submission=score_events(samples, turn_labels, num_samples=num_samples)))
        versions = sorted({call["recorded_version"] or "unknown" for call in calls})
        by_version = {}
        for version in versions:
            metrics = summarize([call for call in calls if (call["recorded_version"] or "unknown") == version])
            metrics["latency_thresholds"] = latency_thresholds(version, metrics["summary"], metrics["groups"])
            by_version[version] = metrics
        report = dict(calls=calls, **summarize(calls), by_version=by_version)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    except (OSError, ValueError, TypeError, KeyError, wave.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

"""Causal replay decisions and scoring on the original microphone sample clock."""

from dataclasses import dataclass
from math import ceil, inf, isfinite
from time import perf_counter, sleep

RATE = 16_000
BLOCK = 2_560
SCORING_PROTOCOL = "eof-inclusive-v1"


def chunks(samples):
    for start in range(0, len(samples), BLOCK):
        end = min(start + BLOCK, len(samples))
        yield end, samples[start:end]


def wait_for_frame(epoch, sample, *, clock=perf_counter, sleep=sleep):
    """Release each block on the original audio clock and retain any backlog."""
    deadline = epoch + sample / RATE
    now = clock()
    if now < deadline:
        sleep(deadline - now)
        now = clock()
    return now, max(0.0, (now - deadline) * 1000)


def validate_target_audio_availability(trace, *, microphone_sha256, target_sha256, sample_count):
    """Read per-block release times on the 16 kHz microphone clock."""
    if (not isinstance(trace, dict) or trace.get("microphone_sha256") != microphone_sha256
            or trace.get("target_sha256") != target_sha256):
        raise ValueError("Target-audio availability checksums differ from the input files")
    frames = trace.get("frames")
    if not isinstance(frames, list) or len(frames) != (sample_count + BLOCK - 1) // BLOCK:
        raise ValueError("Target-audio availability must cover the complete input timeline")
    releases = []
    for frame, (end, _) in zip(frames, chunks(range(sample_count)), strict=True):
        if not isinstance(frame, dict) or frame.get("sample") != end:
            raise ValueError("Target-audio availability block does not match the microphone clock")
        release = frame.get("available_sample")
        if type(release) is not int or release < end or (releases and release < releases[-1]):
            raise ValueError("Target-audio availability must be causal and ordered")
        releases.append(release)
    return releases


def target_observation(score, *, low, high):
    if not 0 <= low <= high <= 1:
        raise ValueError("Target thresholds must be ordered and between 0 and 1")
    if score is None:
        return None
    if not 0 <= score <= 1:
        raise ValueError("Target scores must be between 0 and 1")
    if score >= high:
        return True
    return False if score < low else None


def validate_target_trace(artifact, *, audio_sha256, sample_count):
    if artifact["audio_sha256"] != audio_sha256:
        raise ValueError("Target trace microphone checksum differs from the input")
    frames = artifact["frames"]
    ready = artifact["reference_ready_sample"]
    if not 0 <= ready <= sample_count or len(frames) != (sample_count + BLOCK - 1) // BLOCK:
        raise ValueError("Target trace does not cover the input timeline")
    previous = 0
    for frame, (end, _) in zip(frames, chunks(range(sample_count)), strict=True):
        score, tail = frame["score"], frame["tail_sample"]
        if frame["end_sample"] != end or (end <= ready and score is not None):
            raise ValueError("Target trace block was misaligned or scored before reference availability")
        if tail is not None and (score is None or not max(previous, ready) < tail <= end):
            raise ValueError("Target trace tail lies outside its scored block")
        target_observation(score, low=0, high=1)
        previous = end
    return frames


class TurnFusion:
    """Confirm one completion per attributed speaking turn."""

    def __init__(self, *, require_target=False):
        self.require_target = require_target
        self.speaking_turn = False
        self.pending_at = None

    def feed(self, state, sample, *, quiet=False, target=None):
        if state == "blank":
            return None
        if self.require_target and target is None:
            self.pending_at = None
            return None
        belongs = target is True if self.require_target else True
        if state == "speech" and belongs:
            self.speaking_turn = True
            self.pending_at = None
            return None
        if state == "incomplete" and (belongs or not self.require_target):
            self.pending_at = None
            return None
        if not self.speaking_turn:
            return None
        if target is True and self.pending_at is not None:
            self.pending_at = None
        if state == "complete" and quiet and target is not True:
            return self._commit("vad_confirmed")
        if self.pending_at is not None and sample > self.pending_at:
            return self._commit("model_confirmed")
        if state == "complete":
            self.pending_at = sample
        return None

    def _commit(self, reason):
        self.speaking_turn = False
        self.pending_at = None
        return reason


class EndpointRecheck:
    """Recheck an activity-blocked endpoint using later, already observed evidence."""

    def __init__(self, *, hold_samples, require_completion=True):
        self.hold_samples = hold_samples
        self.require_completion = require_completion
        self.deadline = None

    def feed(self, sample, *, candidate, active, complete, speaking):
        if speaking:
            self.deadline = None
            return None
        if self.deadline is not None and sample > self.deadline:
            self.deadline = None
        if self.deadline is not None:
            if not active and (complete or not self.require_completion):
                self.deadline = None
                return "rechecked"
            return None
        if candidate:
            if not active:
                return "immediate"
            self.deadline = sample + self.hold_samples
        return None


@dataclass(frozen=True)
class Label:
    start_sample: int
    end_sample: int
    tail_sample: int | None


def nearest_rank(values, fraction):
    if not values:
        return None
    value = sorted(values)[ceil(len(values) * fraction) - 1]
    return value if isfinite(value) else None


def score_events(samples, labels, *, num_samples=None, availability_ms=None):
    """Score disjoint regions, including the final block clock at recording end."""
    pending = iter(sorted(samples))
    sample = next(pending, None)
    missed = early = duplicates = background_false = background_regions = unmatched = 0
    delays = []
    previous_end = 0
    for label in sorted(labels, key=lambda row: row.start_sample):
        start, end, tail = label.start_sample, label.end_sample, label.tail_sample
        if start < previous_end or start >= end or (tail is not None and not start <= tail < end):
            raise ValueError("Labels must be valid, disjoint [start, end) regions")
        previous_end = end
        while sample is not None and sample < start:
            unmatched += 1
            sample = next(pending, None)
        matches = []
        while sample is not None and (sample < end or sample == end == num_samples):
            matches.append(sample)
            sample = next(pending, None)
        if tail is None:
            background_regions += 1
            background_false += bool(matches)
            continue
        duplicates += max(0, len(matches) - 1)
        early += bool(matches and matches[0] < tail - 80 * RATE // 1000)
        delay = (matches[0] - tail) * 1000 / RATE if matches else inf
        if matches and availability_ms is not None:
            delay += availability_ms[matches[0]]
        if delay > 3000:
            missed += 1
            delay = inf
        delays.append(delay)
    if sample is not None:
        unmatched += 1 + sum(1 for _ in pending)
    return dict(labelled_turns=len(delays), background_regions=background_regions,
                missed=missed, early=early, duplicates=duplicates, background_false=background_false,
                unmatched=unmatched, p90_ms=nearest_rank(delays, .9))


def compare_reports(reference, candidate, *, labels=None):
    for report in (reference, candidate):
        if report["model"] == "recorded" or not report["evaluated_commit"] or report["reporter_dirty"]:
            raise ValueError("Compare clean, versioned model replays")
    reference_input, candidate_input = (row["input_sha256"] for row in (reference, candidate))
    for key in ("audio", "labels"):
        if not reference_input.get(key) or reference_input[key] != candidate_input.get(key):
            raise ValueError("Comparison requires identical microphone audio and labels")
    before, after = reference["summary"], candidate["summary"]
    rescored = reference.get("scoring_protocol") != candidate.get("scoring_protocol")
    if rescored:
        if labels is None or candidate.get("scoring_protocol") != SCORING_PROTOCOL:
            raise ValueError("Comparison across scoring protocols requires the original labels")
        before = score_events([item["sample"] for item in reference["decisions"]],
                              labels, num_samples=reference["input_samples"])
    delta = {}
    if before["labelled_turns"]:
        for key in ("missed", "early", "duplicates", "p90_ms"):
            delta[key] = after[key] - before[key] if before[key] is not None and after[key] is not None else None
    if before["background_regions"]:
        delta["background_false"] = after["background_false"] - before["background_false"]
    return dict(reference_version=reference["version"], reference_commit=reference["evaluated_commit"],
                reference_model=reference["model"], reference_rescored=rescored, delta=delta)

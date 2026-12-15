"""Score an attributed speaker's absence on a measured replay clock."""

from bisect import bisect_left, bisect_right
from collections import deque
from math import ceil

from .streaming_replay import RATE, target_observation


def diarizer_chunk_bounds(sample_count, processor):
    """Use complete native windows and keep their original input release points."""
    first_end = processor.num_samples_first_audio_chunk
    if first_end > sample_count:
        return
    yield 0, 0, first_end
    for frame in range(processor.num_mel_frames_per_step, sample_count, processor.num_mel_frames_per_step):
        start = processor.audio_chunk_start(frame)
        end = start + processor.num_samples_per_audio_chunk
        if end > sample_count:
            return
        yield frame, start, end


def speaker_tail_events(trial, *, absence_ms=300):
    target_slot = trial["enrolled_speaker"]
    frame_samples = round(trial["diarizer_frame_seconds"] * RATE)
    if frame_samples <= 0 or target_slot < 0 or absence_ms <= 0:
        raise ValueError("Expected positive durations and an enrolled speaker")
    activity_frames = ceil(.3 * RATE / frame_samples)
    confirmation_frames = ceil(absence_ms * RATE / (1000 * frame_samples))
    events = []
    active_frames = absent_frames = tail = previous_received = previous_available = 0
    armed = False
    for index, frame in enumerate(trial["frames"]):
        received = frame["received_sample"]
        available = frame["available_sample"]
        scores = frame["speaker_scores"]
        frame_end = (index + 1) * frame_samples
        if (frame["index"] != index or not max(frame_end, previous_received) <= received <= trial["samples"]
                or available < max(received, previous_available) or target_slot >= len(scores)):
            raise ValueError("Speaker predictions must stay aligned with the original microphone clock")
        previous_received, previous_available = received, available
        target = target_observation(scores[target_slot], low=.35, high=.60)
        if target is True:
            active_frames += 1
            armed = armed or active_frames >= activity_frames
            absent_frames = 0
            tail = frame_end
        else:
            active_frames = 0
            absent_frames = absent_frames + 1 if armed and target is False else 0
            if absent_frames == confirmation_frames:
                events.append(dict(tail_sample=tail, sample=received, available_sample=available))
                armed = False
    return events


def fused_tail_events(trial, acoustic_decisions, *, absence_ms=200, acoustic_states=None):
    """Replay the first eligible speaker or quiet confirmation for one speech burst."""
    candidates = [dict(event, cause="target_tail") for event in speaker_tail_events(trial, absence_ms=absence_ms)]
    for event in acoustic_decisions:
        if event["cause"] == "vad_confirmed":
            sample = event["sample"]
            available = sample + ceil(event["availability_delay_ms"] * RATE / 1000)
            candidates.append(dict(sample=sample, available_sample=available, cause="quiet_target_confirmed"))
    candidates.sort(key=lambda event: event["available_sample"])
    acoustic_samples = [row["sample"] for row in acoustic_states] if acoustic_states is not None else []

    frame_samples = round(trial["diarizer_frame_seconds"] * RATE)
    slot = trial["enrolled_speaker"]
    target_frames = iter(trial["frames"])
    pending = next(target_frames, None)
    recent = deque()
    emitted = []
    previously_closed = 0
    for event in candidates:
        available = event["available_sample"]
        while pending is not None and pending["available_sample"] <= available:
            if pending["speaker_scores"][slot] >= .50:
                recent.append((pending["index"] + 1) * frame_samples)
            pending = next(target_frames, None)
        while recent and recent[0] <= max(previously_closed, available - RATE):
            recent.popleft()
        if event["cause"] == "target_tail" and acoustic_states is not None:
            start = bisect_left(acoustic_samples, event["tail_sample"])
            end = bisect_right(acoustic_samples, available)
            observed = [row["quiet"] for row in acoustic_states[start:end]
                        if row["sample"] + (row["queue_ms"] + row["processing_ms"]) * RATE / 1000 <= available]
            if not observed or any(observed):
                continue
        if event["cause"] == "quiet_target_confirmed":
            usable = [sample for sample in recent if sample <= event["sample"]]
            if len(usable) * frame_samples < .3 * RATE:
                continue
            event["tail_sample"] = usable[-1]
        if event["tail_sample"] > previously_closed:
            emitted.append(event)
            previously_closed = available
    return emitted

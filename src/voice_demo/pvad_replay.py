"""Generate target-speaker evidence without filtering, padding, or shifting PCM."""

from dataclasses import dataclass

import numpy as np

from .pvad import ENROLLMENT_SAMPLES, HOP
from .streaming_replay import chunks


@dataclass(frozen=True)
class ReferenceSpan:
    start_sample: int
    end_sample: int


def reference_audio(audio, spans):
    sections = []
    previous_end = 0
    for span in spans:
        start, end = span.start_sample, span.end_sample
        if not previous_end <= start < end <= len(audio):
            raise ValueError("Reference spans must be ordered, disjoint and within the source WAV")
        sections.append(audio[start:end])
        previous_end = end
    if sum(map(len, sections)) < ENROLLMENT_SAMPLES:
        raise ValueError("Select at least two seconds of inspected reference speech")
    return np.concatenate(sections)


def score_blocks(audio, speaker, score, *, ready_sample, tail_threshold):
    if not 0 <= ready_sample <= len(audio):
        raise ValueError("Reference availability must be within the recording")
    if not 0 <= tail_threshold <= 1:
        raise ValueError("Tail threshold must be between 0 and 1")
    mel = np.zeros((1, 80, 15), dtype=np.float32)
    gru = np.zeros((2, 1, 256), dtype=np.float32)
    next_hop = (ready_sample + HOP - 1) // HOP * HOP
    frames = []
    for end, _ in chunks(audio):
        peak = tail = None
        while next_hop + HOP <= end:
            probability, mel, gru = score(audio[next_hop:next_hop + HOP], speaker, mel, gru)
            next_hop += HOP
            peak = probability if peak is None else max(peak, probability)
            if probability >= tail_threshold:
                tail = next_hop
        frames.append(dict(end_sample=end, score=peak, tail_sample=tail))
    return frames

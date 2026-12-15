"""Speaker attribution and time-aligned output for offline blind separation."""

from math import isfinite

import numpy as np


def calibrate_tracks(mixture, tracks):
    """Match the mixture's summed magnitude with one gain shared by all sources."""
    magnitudes = np.abs(tracks)
    total = magnitudes.sum(dtype=np.float64)
    if not total:
        return np.zeros_like(tracks)
    mixture_gain = np.abs(mixture).sum(dtype=np.float64) / total
    peak_gain = (32767 / 32768) / float(magnitudes.max())
    return tracks * min(mixture_gain, peak_gain)


def select_track(scores, *, minimum, margin):
    """Use speaker similarity, leaving low-confidence and ambiguous windows unknown."""
    candidates = sorted(
        ((score, index) for index, score in enumerate(scores) if score is not None and isfinite(score)),
        reverse=True,
    )
    if not candidates or candidates[0][0] < minimum:
        return None
    if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < margin:
        return None
    return candidates[0][1]


def assemble_target(raw, selections, *, window):
    """Overlap-add aligned windows. An unknown window contributes the original audio."""
    ramp = np.sin(np.pi * (np.arange(window) + .5) / window) ** 2
    total = np.zeros(len(raw), dtype=np.float32)
    weights = np.zeros_like(total)
    for start, target in selections:
        stop = min(start + window, len(raw))
        segment = raw[start:stop] if target is None else target
        if len(segment) != stop - start:
            raise ValueError("Separator output changed the input sample count")
        weight = ramp[:len(segment)]
        total[start:stop] += segment * weight
        weights[start:stop] += weight
    return np.divide(total, weights, out=raw.copy(), where=weights > 0)

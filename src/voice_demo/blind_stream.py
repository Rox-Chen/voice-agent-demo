"""Continuous two-track stitching and reference-free turn attribution."""

from collections import deque

import numpy as np

from .separation_replay import calibrate_tracks
from .turn import BLOCK, DurationGate


def calibrate_stream_block(microphone, tracks):
    """Keep relative track levels with float32 PCM for the WebCall models."""
    return calibrate_tracks(microphone, tracks).astype(np.float32, copy=False)


class TrackStitch:
    """Keep track ordering across overlapping predictions and emit finalized samples."""

    def __init__(self, overlap, *, blend=1.0):
        if overlap <= 0:
            raise ValueError("Expected a positive overlap")
        self.overlap = overlap
        self.blend = blend
        self.tail = None
        self.swapped = False

    def feed(self, tracks):
        tracks = np.asarray(tracks, dtype=np.float32)
        if (tracks.ndim != 2 or tracks.shape[0] != 2 or tracks.shape[1] < 2 * self.overlap
                or not np.isfinite(tracks).all()):
            raise ValueError("Expected two finite tracks with an overlap and a new hop")
        if self.swapped:
            tracks = tracks[::-1]
        output = tracks[:, :-self.overlap].copy()
        if self.tail is not None:
            head = tracks[:, :self.overlap]
            # The 8 kHz SkiM decoder has a four-sample synthesis overlap. Its
            # recurrent stream owns track order when the waveform evidence is too short.
            if self.overlap >= 32:
                dot = self.tail @ head.T
                norms = np.linalg.norm(self.tail, axis=1)[:, None] * np.linalg.norm(head, axis=1)
                cosine = dot / np.maximum(norms, 1e-10)
                if cosine[0, 1] + cosine[1, 0] > cosine[0, 0] + cosine[1, 1] + .15:
                    tracks = tracks[::-1]
                    output = tracks[:, :-self.overlap].copy()
                    self.swapped = not self.swapped
            output[:, :self.overlap] = (self.tail + tracks[:, :self.overlap]) * self.blend
        self.tail = tracks[:, -self.overlap:].copy()
        return output


class PrimaryTrack:
    """Hold a conversational onset until its endpoint, with no enrollment or embeddings."""

    def __init__(self):
        self.background = set()
        self.initial_activity = [0, 0]
        self.quiet = [0, 0]
        self.frames = 0
        self.finish_turn()

    def finish_turn(self):
        self.selected = None
        self.candidate = None
        self.candidate_frames = 0

    def update(self, rms, active):
        self.frames += 1
        if self.frames <= 3:
            for track in (0, 1):
                self.initial_activity[track] += bool(active[track])
            if self.frames == 3 and sum(count == 3 for count in self.initial_activity) == 1:
                self.background = {self.initial_activity.index(3)}
            return None
        for track in (0, 1):
            self.quiet[track] = 0 if active[track] else self.quiet[track] + 1
            if self.quiet[track] >= 12:
                self.background.discard(track)
        if self.selected is not None:
            return self.selected
        candidates = [track for track in (0, 1) if active[track] and track not in self.background]
        proposal = None
        if len(candidates) == 1:
            proposal = candidates[0]
        elif len(candidates) == 2:
            loudest = int(rms[1] > rms[0])
            if rms[loudest] >= 1.6 * rms[1 - loudest]:
                proposal = loudest
        self.candidate_frames = self.candidate_frames + 1 if proposal == self.candidate else 1
        self.candidate = proposal
        if proposal is not None and self.candidate_frames == 3:
            self.selected = proposal
        return self.selected


class LivePrimaryAudio:
    """Adapt separated audio to the fixed microphone-block contract of WebCall."""

    def __init__(self, separator, make_vad, min_rms):
        self.separator = separator
        self.vads = (make_vad(), make_vad())
        self.gates = (DurationGate(min_rms), DurationGate(min_rms))
        self.min_rms = min_rms
        self.selector = PrimaryTrack()
        self.pending = np.empty((2, 0), dtype=np.float32)
        self.raw = deque()
        self.waiting = deque()

    def feed(self, audio):
        self.raw.append(audio)
        self.pending = np.concatenate((self.pending, self.separator.feed(audio)), axis=1)
        if self.pending.shape[1] < BLOCK:
            return np.zeros_like(audio)
        block, self.pending = self.pending[:, :BLOCK], self.pending[:, BLOCK:].copy()
        tracks = calibrate_stream_block(self.raw.popleft(), block)
        levels = np.sqrt(np.mean(tracks ** 2, axis=1))
        active = tuple(gate.accepts(vad.score(track), level)
                       for track, level, gate, vad in zip(tracks, levels, self.gates, self.vads, strict=True))
        if self.selector.frames < 3:
            active = tuple(bool(level >= self.min_rms) for level in levels)
        chosen = self.selector.update(levels, active)
        self.waiting.append(tracks)
        if len(self.waiting) <= 2:
            return np.zeros_like(audio)
        ready = self.waiting.popleft()
        return ready[chosen] if chosen is not None else np.zeros_like(audio)

    def finish_turn(self):
        self.selector.finish_turn()

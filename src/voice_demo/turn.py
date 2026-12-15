"""Consume fixed 32 ms samples and emit at most one decision per turn."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
import re

import numpy as np

from .policy import (DEFAULT_PROFILE, FUSION_PROFILE, SMART_TURN_PAUSE_MS, SMART_TURN_THRESHOLD,
                     Decision, FusionPolicy, choose)
from .semantic import SemanticTracker

RATE = 16_000
BLOCK = 512
BLOCK_MS = 32
DEFAULT_MIN_RMS = .006
QUIET = np.zeros(BLOCK, dtype=np.float32)


class DurationGate:
    """Foreground heuristic for the supported near-mic, quieter-background setup."""

    def __init__(self, min_rms=DEFAULT_MIN_RMS, noise_ratio=3.0):
        self.min_rms = min_rms
        self.noise_ratio = noise_ratio
        self.floor = .001

    def accepts(self, vad: float, rms: float) -> bool:
        if vad < .25:
            bounded = min(rms, self.min_rms / 2)
            self.floor = .97 * self.floor + .03 * bounded
        return vad >= .50 and rms >= max(self.min_rms, self.floor * self.noise_ratio)


INTERRUPT_PHRASES = ("等一下", "等一等", "等等", "先停一下", "停一下", "先别说", "别说了",
                     "打断一下", "我想打断", "我打断一下", "先听我说", "听我说", "让我说")
INTERRUPT_PREFIXES = ("你可以先", "能不能先", "麻烦你", "你再", "你先", "请先", "你", "请", "")


@dataclass(frozen=True)
class Interruption:
    text: str
    frames: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class RecoveredTranscript:
    text: str


class InterruptDetector:
    """During playback, require a near-field onset and a locally recognized stop phrase."""

    def __init__(self, models, min_rms=DEFAULT_MIN_RMS):
        self.models = models
        self.vad = models.vad()
        self.gate = DurationGate(min_rms)
        self.reset()

    def reset(self):
        self.vad.reset()
        self.frames = deque(maxlen=64)
        self.stream = None
        self.voiced = 0
        self.quiet = 0

    def feed(self, block, playback_text=""):
        foreground = self.gate.accepts(self.vad.score(block), float(np.sqrt(np.mean(block * block))))
        if self.stream is None:
            self.frames.append(block)
            self.voiced = self.voiced + 1 if foreground else 0
            if self.voiced < 3:
                while len(self.frames) > 8:
                    self.frames.popleft()
                return None
            self.stream = self.models.asr()
            text = self.stream.feed(np.concatenate(self.frames))
        else:
            self.frames.append(block)
            self.voiced += int(foreground)
            text = self.stream.feed(block if foreground else QUIET) if self.voiced < 54 else ""

        self.quiet = 0 if foreground else self.quiet + 1
        if self.voiced >= 10 and self.voiced < 54:
            if self.quiet == 6 and not self._matches(text, playback_text):
                text = self.stream.finish() or text
            if self._matches(text, playback_text):
                return Interruption(text, tuple(self.frames))
        if self.quiet >= 6:
            self.reset()
        return None

    @staticmethod
    def _matches(text, playback_text):
        spoken = re.sub(r"[^\w]", "", text or "").lstrip("嗯呃喂啊")
        playback = re.sub(r"[^\w]", "", playback_text)
        return any(phrase not in playback and any(spoken.startswith(prefix + phrase)
                                                   for prefix in INTERRUPT_PREFIXES)
                   for phrase in INTERRUPT_PHRASES)


@dataclass(frozen=True)
class TurnEvent:
    action: Decision
    text: str
    sample: int
    silence_ms: int
    score: float | None
    _final_text: Callable[[], str] | None = field(default=None, repr=False, compare=False)
    semantic_score: float | None = None
    semantic_state: str | None = None
    audio_threshold: float = SMART_TURN_THRESHOLD

    def finalize(self):
        """Collect the transcript after the acoustic decision."""
        if self._final_text is None:
            return self
        text = self._final_text().strip()
        return replace(self, action=self.action if text else Decision.DROP, text=text, _final_text=None)


class TurnEngine:
    def __init__(self, models, profile=DEFAULT_PROFILE, min_rms=DEFAULT_MIN_RMS, *,
                 semantic_scorer=None, submit_semantic=None, fusion_policy=None, denoiser=None,
                 asr_audio=None, require_acoustic_end=False):
        self.models = models
        self.vad = models.vad()
        self.profile = profile
        self.gate = DurationGate(min_rms)
        self.fusion_policy = fusion_policy or FusionPolicy()
        if profile == FUSION_PROFILE and semantic_scorer is None:
            raise ValueError("融合判停需要 FireRedChat 中文判停模型。")
        self.semantic = (SemanticTracker(semantic_scorer, submit=submit_semantic)
                         if profile == FUSION_PROFILE else None)
        self.denoiser = denoiser
        self.asr_audio = asr_audio
        self.require_acoustic_end = require_acoustic_end
        self.sample = 0
        self.reset()

    def reset(self, *, reset_audio=True):
        self.recent = deque(maxlen=8)
        self.asr_recent = deque(maxlen=8)
        self.audio = deque(maxlen=250)
        self.stream = None
        self.onset_blocks = 0
        self.turn_samples = 0
        self.foreground_blocks = 0
        self.peak_rms = 0.0
        self.silence_ms = 0
        self.text = ""
        self.score = None
        self.speech_end = self.sample
        self.semantic_after = self.sample
        self.last_semantic = None
        self.rechecked_audio = False
        if self.semantic is not None:
            self.semantic.reset()
        self.vad.reset()
        if reset_audio and self.denoiser is not None:
            self.denoiser.reset()

    def feed(self, block: np.ndarray) -> list[TurnEvent]:
        self.sample += BLOCK
        decoded_block = self.denoiser(block) if self.denoiser is not None else block
        level = float(np.sqrt(np.mean(block * block)))
        foreground = self.gate.accepts(self.vad.score(block), level)
        if foreground:
            self.peak_rms = max(self.peak_rms, level)
            self.speech_end = self.sample
            if self.silence_ms >= SMART_TURN_PAUSE_MS:
                self.semantic_after = self.sample
        if self.stream is None:
            self.recent.append(block)
            self.asr_recent.append(decoded_block)
            self.onset_blocks = self.onset_blocks + 1 if foreground else 0
            if not foreground:
                self.peak_rms = 0.0
            if self.onset_blocks < 3:
                return []
            self.stream = self.models.asr()
            self.foreground_blocks = self.onset_blocks
            self._decode(np.concatenate(self.asr_recent))
            self.audio.extend(self.recent)
            return []

        samples = block if foreground else QUIET
        # Give the ASR branch one extra frame to drain the RNNoise buffer on speech offset.
        asr_samples = decoded_block if foreground or (
            self.denoiser is not None and self.silence_ms == 0) else QUIET
        self.audio.append(samples)
        self.turn_samples += BLOCK
        if foreground:
            self.foreground_blocks += 1
            self.silence_ms = 0
            self.score = None
            self.rechecked_audio = False
        else:
            self.silence_ms += BLOCK_MS

        events = []
        audio_threshold = self.fusion_policy.audio_threshold if self.semantic is not None else SMART_TURN_THRESHOLD
        if (self.silence_ms >= SMART_TURN_PAUSE_MS and self.score is None
                and (self.profile != "fixed-vad" or self.require_acoustic_end)):
            self.score = self.models.smart_score(np.concatenate(self.audio))
            events.append(TurnEvent(Decision.WAIT, "", self.sample, self.silence_ms, self.score,
                                    audio_threshold=audio_threshold))

        semantic_score = None
        semantic_state = None
        if self.semantic is not None:
            # The endpoint must see any ASR revision produced by this same frame.
            self._decode(asr_samples)
            tolerance_samples = self.fusion_policy.transcript_lag_ms * RATE // 1000
            semantic_score = self.semantic.usable_score(self.speech_end, tolerance_samples,
                                                        after=self.semantic_after)
            semantic_state = self.fusion_policy.semantic_state(semantic_score)
            if semantic_score != self.last_semantic:
                events.append(TurnEvent(Decision.WAIT, "", self.sample, self.silence_ms, None,
                                        semantic_score=semantic_score, semantic_state=semantic_state))
                self.last_semantic = semantic_score
            if (semantic_state == "complete" and self.score is not None
                    and self.score < audio_threshold
                    and self.silence_ms >= 512 and not self.rechecked_audio):
                self.score = self.models.smart_score(np.concatenate(self.audio))
                self.rechecked_audio = True
                events.append(TurnEvent(Decision.WAIT, "", self.sample, self.silence_ms, self.score,
                                        audio_threshold=audio_threshold))
        if self.semantic is not None:
            utterance_ms = self.turn_samples * 1000 // RATE - self.silence_ms
            long_turn = utterance_ms >= 1500
            sparse = (long_turn and self.peak_rms < 2.2 * self.gate.min_rms
                      and self.foreground_blocks * BLOCK_MS < .5 * utterance_ms)
            decision = self.fusion_policy.choose(self.score, semantic_score, self.silence_ms,
                                                 sparse_speech=sparse, long_turn=long_turn)
        else:
            # Make the older 2000 ms deadline on the last whole block before it.
            decision_ms = 2000 if self.silence_ms >= (2000 // BLOCK_MS) * BLOCK_MS else self.silence_ms
            utterance_ms = self.turn_samples * 1000 // RATE - self.silence_ms
            decision = choose(self.score, decision_ms, utterance_ms=utterance_ms,
                              strong_signal=self.peak_rms >= 2 * self.gate.min_rms, profile=self.profile)
        if self.require_acoustic_end and decision is Decision.ANSWER:
            if (self.silence_ms < SMART_TURN_PAUSE_MS or self.score is None
                    or self.score < audio_threshold):
                decision = (Decision.CLARIFY if self.silence_ms >= self.fusion_policy.deadline_ms
                            else Decision.WAIT)
        if self.semantic is None and decision is Decision.WAIT and self.turn_samples >= 12 * RATE:
            decision = (Decision.DROP if self.require_acoustic_end and self.silence_ms < SMART_TURN_PAUSE_MS
                        else Decision.CLARIFY)
        if decision is Decision.WAIT:
            if self.semantic is None:
                self._decode(asr_samples)
            return events

        stream, partial_text = self.stream, self.text
        frame_pending = self.semantic is None
        if frame_pending and decision is not Decision.DROP:
            self._send_asr_audio(asr_samples)

        def final_text():
            latest = stream.feed(asr_samples) if frame_pending else partial_text
            return stream.finish() or latest or partial_text

        if decision is Decision.DROP:
            final_text = None
        events.append(TurnEvent(decision, "", self.sample, self.silence_ms, self.score, final_text,
                                semantic_score=semantic_score, semantic_state=semantic_state,
                                audio_threshold=audio_threshold))
        self.reset(reset_audio=False)
        return events

    def _decode(self, samples):
        self._send_asr_audio(samples)
        self.text = self.stream.feed(samples)
        if self.semantic is not None:
            self.semantic.observe(self.text, self.sample)

    def _send_asr_audio(self, samples):
        if self.asr_audio is not None:
            pcm = np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()
            self.asr_audio(pcm)

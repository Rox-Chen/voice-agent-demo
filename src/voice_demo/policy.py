"""Turn decisions are independent of the transport and the model runtimes."""

from dataclasses import dataclass
from enum import Enum

DEFAULT_PROFILE = "audio-turn"
SMART_TURN_THRESHOLD = .5
SMART_TURN_PAUSE_MS = 250
LONG_TURN_MS = 1500
CAUTIOUS_PAUSE_MS = 768
LONG_FUSION_PAUSE_MS = 704
FUSION_PROFILE = "fusion"
FOCUS_PROFILE = "focus"


class Decision(Enum):
    WAIT = "wait"
    ANSWER = "answer"
    CLARIFY = "clarify"
    DROP = "drop"


@dataclass(frozen=True)
class FusionPolicy:
    min_pause_ms: int = 256
    confirmation_ms: int = 900
    deadline_ms: int = 2000
    audio_threshold: float = SMART_TURN_THRESHOLD
    complete_score: float = .80
    incomplete_score: float = .35
    transcript_lag_ms: int = 160

    def semantic_state(self, score):
        if score is None:
            return "unavailable"
        if score >= self.complete_score:
            return "complete"
        if score <= self.incomplete_score:
            return "incomplete"
        return "uncertain"

    def choose(self, audio: float | None, semantic: float | None, silence_ms: int,
               *, sparse_speech=False, long_turn=False) -> Decision:
        if silence_ms < self.min_pause_ms:
            return Decision.WAIT
        if sparse_speech:
            return Decision.DROP if silence_ms >= self.confirmation_ms else Decision.WAIT
        state = self.semantic_state(semantic)
        acoustic_end = audio is not None and audio >= self.audio_threshold
        if state == "complete":
            if acoustic_end:
                required_pause = LONG_FUSION_PAUSE_MS if long_turn else self.min_pause_ms
            else:
                required_pause = self.confirmation_ms
            if silence_ms >= required_pause:
                return Decision.ANSWER
        if (state == "uncertain" and acoustic_end
                and silence_ms >= max(CAUTIOUS_PAUSE_MS, self.confirmation_ms)):
            return Decision.ANSWER
        if silence_ms >= self.deadline_ms:
            return Decision.CLARIFY
        return Decision.WAIT


def choose(
    score: float | None,
    silence_ms: int,
    *,
    utterance_ms: int = 0,
    strong_signal: bool = True,
    profile: str = DEFAULT_PROFILE,
) -> Decision:
    """Decide whether the audio turn has ended."""
    if profile == "fixed-vad":
        return Decision.ANSWER if silence_ms >= 600 else Decision.WAIT
    short_and_clear = strong_signal and utterance_ms < LONG_TURN_MS
    min_pause_ms = SMART_TURN_PAUSE_MS if profile == "smart-turn" or short_and_clear else CAUTIOUS_PAUSE_MS
    if silence_ms >= min_pause_ms and score is not None and score >= SMART_TURN_THRESHOLD:
        return Decision.ANSWER
    fallback_ms = 2000 if profile == "smart-turn" else 900
    return Decision.ANSWER if silence_ms >= fallback_ms else Decision.WAIT

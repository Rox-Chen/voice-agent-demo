"""Track anonymous speaker activity and keep ASR segments separate from turns."""


import asyncio
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from .semantic import SemanticTracker
from .turn import RATE, RecoveredTranscript

MANUAL_LIMIT_SAMPLES = 12 * RATE
CONFIRMATION_SAMPLES = 120 * RATE // 1000
# A speaker-score batch can cover several capture blocks. Still give new
# microphone audio time to arrive while the tentative text is being scored.
CONTINUATION_SAMPLES = 240 * RATE // 1000
PREFERENCE_SAMPLES = 15 * RATE
LOCK_SAMPLES = RATE // 5
CLEAR_END_SAMPLES = 160 * RATE // 1000


class SpeakerSegments:
    """Use a new, stable speaker against an established background track."""

    def __init__(self, frame_samples=160):
        self.frame_samples = frame_samples
        self.sample = 0
        self.runs = []
        self.target = None
        self.tail = None
        self.clear_end = 0
        self.revision = 0
        self.onset = None
        self.preferred_slot = None
        self.preferred_until = 0

    def prefer(self, slot):
        self.preferred_slot = slot
        self.preferred_until = self.sample + PREFERENCE_SAMPLES

    def clear_preference(self):
        self.preferred_slot = None

    def finish_turn(self):
        if self.target is not None:
            self.runs[self.target] = 0
        self.target = self.tail = self.onset = None
        self.clear_end = 0

    def update(self, scores, *, allow_onset=True, first_allowed_sample=0):
        if not scores or any(not 0 <= score <= 1 for score in scores):
            raise ValueError("Invalid speaker score")
        if self.runs and len(scores) != len(self.runs):
            raise ValueError("Speaker slots must stay consistent")
        self.sample += self.frame_samples
        self.runs = [run + self.frame_samples if score >= .60 else 0
                     for run, score in zip(self.runs or [0] * len(scores), scores)]
        if self.target is None:
            if self.preferred_slot is not None and self.sample >= self.preferred_until:
                self.clear_preference()
            if not allow_onset:
                return None
            # The mixed background can have started before the gate. A new
            # speaker needs a full active run on the open side of the gate.
            open_duration = (self.sample - first_allowed_sample) // self.frame_samples * self.frame_samples
            open_runs = [min(run, open_duration) for run in self.runs]
            if self.preferred_slot is not None:
                if open_runs[self.preferred_slot] < LOCK_SAMPLES:
                    return None
                self.target = self.preferred_slot
            else:
                newcomers = [slot for slot, run in enumerate(open_runs)
                             if 0 < run <= LOCK_SAMPLES
                             and self.sample - self.runs[slot] >= first_allowed_sample - LOCK_SAMPLES]
                background = any(run >= RATE // 2 for run in self.runs)
                if not background or len(newcomers) != 1 or open_runs[newcomers[0]] < LOCK_SAMPLES:
                    return None
                self.target = newcomers[0]
            self.onset = self.sample - self.runs[self.target]

        score = scores[self.target]
        clear = (allow_onset and self.tail is not None and score < .20
                 and any(probability >= .80 for slot, probability in enumerate(scores) if slot != self.target))
        # Use a shorter window only while the target is clearly absent and
        # the model still detects a different speaker in the mixture.
        self.clear_end = self.clear_end + self.frame_samples if clear else 0
        if score >= .60:
            if self.tail is None:
                self.revision += 1
            self.tail = self.sample
        elif score >= .35 and self.tail is not None:
            # An intermittent posterior is not positive evidence of absence.
            self.tail = self.sample
        elif self.tail is not None and (self.sample - self.tail >= RATE // 5 or self.clear_end >= CLEAR_END_SAMPLES):
            boundary, self.tail, self.clear_end = self.tail, None, 0
            return boundary
        return None


class SentenceTurn:
    def __init__(self, score, threshold=.80, *, submit=None):
        self.semantic = SemanticTracker(score, submit=submit)
        self.threshold = threshold
        self.finals = []

    def clear(self):
        self.finals.clear()
        self.semantic.reset()

    def accept(self, text, *, continued):
        if not text or not text.strip():
            return None
        self.finals.append(text.strip())
        return self.complete(continued=continued)

    def prefetch(self, texts):
        self._observe("".join(self.finals + texts))

    def _observe(self, full):
        hypothesis = full.rstrip("。！？.!?… ").strip()
        if hypothesis:
            self.semantic.observe(hypothesis, 0)
        return bool(hypothesis)

    def complete(self, *, continued):
        if continued or not self.finals:
            return None
        full = "".join(self.finals)
        if not self._observe(full):
            return None
        score = self.semantic.usable_score(0, 0)
        if score is not None and score >= self.threshold:
            self.clear()
            return full
        return None


@dataclass
class ManualSpeakerEvidence:
    start: int
    end: int | None = None
    sole_activity: Counter[int] = field(default_factory=Counter)
    overlap_samples: int = 0
    confirmed: bool = False

    def observe(self, scores, frame_end, frame_samples):
        if frame_end - frame_samples < self.start or (self.end is not None and frame_end > self.end):
            return
        active = [slot for slot, score in enumerate(scores) if score >= .60]
        if len(active) == 1:
            self.sole_activity[active[0]] += frame_samples
        elif len(active) > 1:
            self.overlap_samples += frame_samples

    def slot(self):
        if len(self.sole_activity) != 1 or self.overlap_samples >= RATE // 10:
            return None
        slot, samples = next(iter(self.sole_activity.items()))
        return slot if samples >= 3 * RATE // 10 else None


class SegmentCall:
    """Attribute PCM before streaming it, while previous segment finals are pending."""

    def __init__(self, model, recognizer, scorer, observe=lambda *args, **kwargs: None, *,
                 submit_semantic=None, denoiser=None):
        self.model = model
        self.recognizer = recognizer
        self.denoiser = denoiser
        if submit_semantic is None:
            submit_semantic = lambda score, text: asyncio.get_running_loop().run_in_executor(None, score, text)
        self.turn = SentenceTurn(scorer, submit=submit_semantic)
        self.observe = observe
        self._initialize()

    def _initialize(self):
        self.tracker = SpeakerSegments(self.model.frame_samples)
        self.asr_pcm = bytearray()
        self.first_sample = self.received_sample = self.sent_sample = 0
        self.listening_start = 0
        self.pending = deque()
        self.confirmation_samples = {}
        self.final_revision = None
        self.gap_has_other_speaker = False
        self.failed = False
        self.turn_has_recovery = False
        self.last_boundary = 0
        self.manual_start = None
        self.manual_final = None
        self.manual_evidence = None
        self.playback_scores = deque(maxlen=3 * RATE // self.model.frame_samples)
        self.interrupt_evidence = None

    @property
    def manual_active(self):
        return self.manual_start is not None

    async def begin_manual(self):
        if self.manual_active:
            return False
        await self.close()
        if self.denoiser is not None:
            self.denoiser.reset()
        self.turn_has_recovery = False
        self.tracker.finish_turn()
        self.tracker.clear_preference()
        self.failed = False
        self.last_boundary = 0
        self.sent_sample = self.manual_start = self.received_sample
        self.manual_evidence = ManualSpeakerEvidence(self.manual_start)
        self.observe("manual_turn_started", input_start_sample=self.manual_start)
        return True

    def seal_manual(self):
        if not self.manual_active or self.manual_final is not None:
            return None
        self._flush_manual_audio()
        self.manual_final = self.recognizer.finish_segment()
        if self.manual_final is None:
            self.manual_start = None
            self.discard_manual_speaker()
            self.observe("manual_turn_failed", reason="no_asr_task")
        else:
            self.last_boundary = self.received_sample
            self.manual_evidence.end = self.last_boundary
            self.observe("manual_turn_sealed", input_end_sample=self.last_boundary)
        return self.manual_final

    async def complete_manual(self, pending):
        text = await pending
        if self.manual_final is not pending:
            return None
        self.manual_start = self.manual_final = None
        self.sent_sample = self.received_sample
        if isinstance(text, RecoveredTranscript):
            text = text.text
        text = (text or "").strip()
        self.observe("manual_segment_final", characters=len(text))
        if not text:
            self.discard_manual_speaker()
        return text or None

    def confirm_manual_speaker(self):
        evidence = self.manual_evidence
        if evidence is not None and evidence.end is not None:
            evidence.confirmed = True
            self._resolve_manual_speaker()

    def discard_manual_speaker(self):
        self.manual_evidence = None

    def _resolve_manual_speaker(self):
        evidence = self.manual_evidence
        if evidence is None or not evidence.confirmed or self.tracker.sample < evidence.end:
            return
        slot = evidence.slot()
        self.discard_manual_speaker()
        if slot is not None:
            self.tracker.prefer(slot)
        self.observe("manual_speaker_preference", target=slot)

    async def reset(self):
        await self.close()
        self.model.reset()
        if self.denoiser is not None:
            self.denoiser.reset()
        self._initialize()

    async def close(self):
        futures = [future for _, future in self.pending]
        if self.manual_final is not None:
            futures.append(self.manual_final)
        self.manual_start = self.manual_final = None
        self.discard_manual_speaker()
        self.interrupt_evidence = None
        self.playback_scores.clear()
        self.pending.clear()
        self.confirmation_samples.clear()
        self.turn.clear()
        self.final_revision = None
        for future in futures:
            future.cancel()
        await asyncio.gather(*futures, return_exceptions=True)
        await self.recognizer.close()

    async def feed(self, samples, *, listening=True, interrupt_samples=0):
        score_task = asyncio.to_thread(self.model.feed, samples)
        if self.denoiser is None:
            decoded_samples, frames = samples, await score_task
        else:
            decoded_samples, frames = await asyncio.gather(
                asyncio.to_thread(self.denoiser, samples), score_task)
        asr_pcm = np.clip(decoded_samples * 32768, -32768, 32767).astype("<i2").tobytes()
        self.asr_pcm.extend(asr_pcm)
        self.received_sample += len(samples)
        was_manual = self.manual_active
        if not listening or was_manual:
            self.listening_start = self.received_sample
        if interrupt_samples and listening and not was_manual:
            self.interrupt_evidence = ManualSpeakerEvidence(
                max(self.first_sample, self.received_sample - interrupt_samples), self.received_sample)
        elif not listening:
            self.interrupt_evidence = None
        outgoing = bytearray()
        forward = listening and not was_manual and self.interrupt_evidence is None
        if forward or was_manual:
            self.playback_scores.clear()
        for scores in frames:
            if not forward and not was_manual:
                self.playback_scores.append((self.tracker.sample + self.tracker.frame_samples, scores))
            # Scores arrive late and may still describe audio captured while muted.
            self._update(scores, outgoing, forward and self.tracker.sample >= self.listening_start,
                         first_allowed_sample=self.listening_start)
        self._recover_interruption(outgoing)
        if outgoing:
            self.recognizer.feed_nowait(bytes(outgoing))
        discard = max(0, min(self.tracker.sample, self.received_sample - 2 * RATE) - self.first_sample)
        if self.interrupt_evidence is not None:
            discard = min(discard, self.interrupt_evidence.start - self.first_sample)
        if discard:
            del self.asr_pcm[:2 * discard]
            self.first_sample += discard
        if was_manual:
            if self.manual_active and self.manual_final is None:
                if self.received_sample - self.manual_start > MANUAL_LIMIT_SAMPLES:
                    self.observe("manual_turn_failed", reason="duration")
                    await self.close()
                    self.sent_sample = self.received_sample
                elif listening:
                    outgoing = bytearray()
                    self._append_asr(outgoing, self.sent_sample, self.received_sample)
                    if outgoing:
                        self.recognizer.feed_nowait(bytes(outgoing))
                else:
                    self.sent_sample = self.received_sample
            return None
        complete = self._finals(listening=forward)
        if (complete is None and self.last_boundary and not self.pending and self.tracker.tail is None
                and self.tracker.sample - self.last_boundary >= 4 * RATE):
            self.observe("segment_turn_expired")
            self.turn.clear()
            self.final_revision = None
            self.turn_has_recovery = False
            self.tracker.finish_turn()
            self.failed = False
            self.last_boundary = 0
        return complete

    @property
    def denoise_delay(self):
        return getattr(self.denoiser, "delay_samples", 0) if self.denoiser is not None else 0

    def _append_asr(self, outgoing, start, stop):
        delay = self.denoise_delay
        available_stop = self.first_sample + len(self.asr_pcm) // 2 - delay
        start = max(start, self.first_sample - delay)
        stop = min(stop, available_stop)
        if start >= stop:
            return
        first = 2 * (start + delay - self.first_sample)
        last = 2 * (stop + delay - self.first_sample)
        outgoing.extend(self.asr_pcm[first:last])
        self.sent_sample = stop

    def _flush_manual_audio(self):
        delay = self.denoise_delay
        if delay <= 0:
            return
        remaining = max(0, self.received_sample - self.sent_sample)
        flushed = self.denoiser(np.zeros(delay, dtype=np.float32))
        if remaining:
            pcm = np.clip(flushed * 32768, -32768, 32767).astype("<i2").tobytes()
            self.recognizer.feed_nowait(pcm[-2 * remaining:])
            self.sent_sample = self.received_sample
        self.denoiser.reset()

    def _recover_interruption(self, outgoing):
        evidence = self.interrupt_evidence
        if evidence is None:
            return
        if self.tracker.sample < evidence.end:
            if self.received_sample - evidence.end >= RATE:
                self.interrupt_evidence = None
                self.playback_scores.clear()
                self.observe("interruption_speaker_unconfirmed", reason="scores_late")
            return
        self.interrupt_evidence = None
        width = self.tracker.frame_samples
        history = [(end, scores) for end, scores in self.playback_scores if end - width >= evidence.start]
        self.playback_scores.clear()
        for end, scores in history:
            evidence.observe(scores, end, width)
        slot = evidence.slot()
        if slot is None:
            self.observe("interruption_speaker_unconfirmed")
            return
        # The model has already seen this audio. Replay only the stored scores,
        # starting on their original sample clock and limiting the PCM prefix.
        self.tracker = SpeakerSegments(width)
        self.tracker.sample = history[0][0] - width
        self.tracker.prefer(slot)
        self.sent_sample = max(self.sent_sample, evidence.start)
        self.observe("interruption_input_recovered", target=slot, input_start_sample=evidence.start,
                     input_end_sample=evidence.end, available_sample=self.received_sample)
        for _, scores in history:
            self._update(scores, outgoing, True)

    def _update(self, scores, outgoing, listening, *, first_allowed_sample=0):
        track = self.tracker
        previous_target = track.target
        continuing_segment = track.tail is not None
        awaiting_preference = self.manual_evidence is not None and self.manual_evidence.confirmed
        boundary = track.update(scores, allow_onset=listening and not awaiting_preference,
                                first_allowed_sample=first_allowed_sample)
        if self.manual_evidence is not None:
            self.manual_evidence.observe(scores, track.sample, track.frame_samples)
            self._resolve_manual_speaker()
        if not listening or awaiting_preference:
            track.finish_turn()
            self.gap_has_other_speaker = False
            return
        if track.target is None:
            return
        if previous_target is None:
            self.observe("speaker_locked", target=track.target,
                         onset_sample=max(track.onset, first_allowed_sample),
                         available_sample=self.received_sample)
        if boundary is not None:
            self.gap_has_other_speaker = False
            self.last_boundary = boundary
            self._append_asr(outgoing, self.sent_sample, boundary)
            if outgoing:
                self.recognizer.feed_nowait(bytes(outgoing))
                outgoing.clear()
            self.observe("speaker_tail", tail_sample=boundary, available_sample=self.received_sample,
                         last_sent_sample=self.sent_sample, target=track.target,
                         confirmation_ms=(track.sample - boundary) * 1000 // RATE)
            future = self.recognizer.finish_segment()
            if future is not None:
                self.pending.append((track.revision, future))
            else:
                self.failed = True
                self.observe("segment_failed", reason="no_task")
            return
        if scores[track.target] >= .35 and track.tail is not None:
            # Restore a short gap only if nobody else appeared to be speaking.
            if previous_target is None:
                start = track.onset - RATE * 80 // 1000
            elif continuing_segment and not self.gap_has_other_speaker:
                start = self.sent_sample
            else:
                start = track.sample - track.frame_samples
            self.gap_has_other_speaker = False
            start = max(self.first_sample, self.sent_sample, first_allowed_sample, start)
            stop = min(track.sample, self.received_sample)
            self._append_asr(outgoing, start, stop)
        elif track.tail is not None and any(score >= .35 for slot, score in enumerate(scores) if slot != track.target):
            self.gap_has_other_speaker = True

    def _finals(self, *, listening=True):
        # Finals can become ready during the same score window. Record when
        # each one became visible while keeping their text in microphone order.
        for _, final in self.pending:
            if final.done() and final not in self.confirmation_samples:
                self.confirmation_samples[final] = self.tracker.sample, self.received_sample
                self.observe("segment_confirmation_started", score_sample=self.tracker.sample,
                             available_sample=self.received_sample)
        while self.pending:
            revision, final = self.pending[0]
            observed = self.confirmation_samples.get(final)
            if observed is None:
                return None
            score_sample, capture_sample = observed
            if (self.tracker.sample - score_sample < CONFIRMATION_SAMPLES
                    or self.received_sample - capture_sample < CONTINUATION_SAMPLES):
                if (listening and not self.failed and self.tracker.tail is None
                        and self.pending[-1][0] == self.tracker.revision):
                    self._score_ready_finals()
                return None
            self.pending.popleft()
            del self.confirmation_samples[final]
            text = final.result()
            if isinstance(text, RecoveredTranscript):
                self.turn_has_recovery = True
                text = text.text
            if not text:
                self.failed = True
                self.observe("segment_failed", reason="empty_final")
                continue
            continued = revision != self.tracker.revision or self.tracker.tail is not None or bool(self.pending)
            self.observe("segment_final", characters=len(text), continued=continued)
            self.turn.accept(text, continued=True)
            self.final_revision = revision if text.strip() else None
            if not continued:
                self.observe("semantic_turn", state="pending", source="segment_final")
        if not listening or self.failed or self.tracker.tail is not None or self.final_revision != self.tracker.revision:
            return None
        completed = self.turn.complete(continued=False)
        if completed:
            self.observe("semantic_turn", state="complete", source="segment_final")
            self.final_revision = None
            self.tracker.finish_turn()
            self.tracker.clear_preference()
            recovered, self.turn_has_recovery = self.turn_has_recovery, False
            return RecoveredTranscript(completed) if recovered else completed
        return None

    def _score_ready_finals(self):
        texts = []
        for _, final in self.pending:
            if final not in self.confirmation_samples or final.cancelled() or final.exception() is not None:
                return
            result = final.result()
            text = result.text if isinstance(result, RecoveredTranscript) else result
            if not text or not text.strip():
                return
            texts.append(text.strip())
        # Only predict here. Commit still checks every segment's confirmation
        # window and observes the exact text again before consuming its score.
        self.turn.prefetch(texts)

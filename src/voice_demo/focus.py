"""Causal near-field admission for a single microphone, without enrollment."""


class FocusGate:
    """Use a stricter onset than release; never infer a speaker's identity.

    The near speaker must be louder than the room. Track a decaying reference
    only after sustained speech, so one click cannot suppress the next turn.
    """

    def __init__(self, min_rms):
        self.min_rms = min_rms
        self.reset()

    def reset(self):
        self.run = self.gap = 0
        self.reference = 0.0
        self.floor = self.min_rms / 3

    def accepts(self, vad, rms):
        if vad < .25:
            self.floor += .04 * (min(rms, 3 * self.min_rms) - self.floor)
        active = self.run >= 3
        threshold = max(3 * self.min_rms, 3 * self.floor)
        if active:
            threshold = max(1.6 * self.min_rms, 2 * self.floor, .32 * self.reference)
        if vad >= .5 and rms >= threshold:
            self.run += 1
            self.gap = 0
            if self.run >= 3:
                self.reference = max(.96 * self.reference, min(rms, 12 * self.min_rms))
            return True
        self.gap += 1
        if not active or self.gap >= 5:
            self.run = 0
            self.reference = 0.0
        return False

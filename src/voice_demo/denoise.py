"""Optional RNNoise front end for the existing 16 kHz stream."""

import numpy as np

FRAME = 160


class BufferedDenoiser:
    delay_samples = FRAME

    def __init__(self, process_frame):
        self._process_frame = process_frame
        self.reset()

    def reset(self):
        self._input = np.empty(0, dtype=np.float32)
        self._output = np.zeros(FRAME, dtype=np.float32)

    def __call__(self, samples):
        pending = np.concatenate((self._input, samples))
        end = len(pending) // FRAME * FRAME
        output = [self._output]
        for start in range(0, end, FRAME):
            output.append(self._process_frame(pending[start:start + FRAME]))
        self._input = pending[end:]
        ready = np.concatenate(output)
        self._output = ready[len(samples):]
        return ready[:len(samples)]


class RNNoiseFilter(BufferedDenoiser):
    # BufferedDenoiser waits for a complete frame and RNNoise's analysis /
    # synthesis returns the preceding frame.
    delay_samples = 2 * FRAME

    def __init__(self):
        from pyrnnoise import RNNoise
        from scipy.signal import resample_poly

        self._noise = RNNoise(sample_rate=48000)
        self._resample = resample_poly
        super().__init__(self._denoise)

    def reset(self):
        super().reset()
        self._noise.reset()
        self._dry = np.zeros(FRAME, dtype=np.float32)

    def _denoise(self, frame):
        up = self._resample(frame, 3, 1, padtype="line")
        pcm = np.clip(np.rint(up * 32768), -32768, 32767).astype(np.int16)
        _, denoised = next(self._noise.denoise_chunk(pcm))
        down = self._resample(np.asarray(denoised, dtype=np.float32).reshape(-1), 1, 3, padtype="line")
        # RNNoise's analysis/synthesis is delayed by one frame.
        wet = np.clip(down / 32768, -1.0, 1.0)
        mixed = .75 * self._dry + .25 * wet
        self._dry = frame.copy()
        return mixed

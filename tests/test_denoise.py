import unittest

import numpy as np

from voice_demo.denoise import BufferedDenoiser


class DenoiseBufferTests(unittest.TestCase):
    def test_arbitrary_blocks_preserve_samples_with_one_frame_buffer_delay(self):
        filter_audio = BufferedDenoiser(lambda frame: frame)
        samples = np.arange(2048, dtype=np.float32)
        out = np.concatenate([filter_audio(block) for block in np.split(samples, 4)])
        self.assertEqual(out.size, samples.size)
        np.testing.assert_array_equal(out[:160], 0)
        np.testing.assert_array_equal(out[160:], samples[:-160])

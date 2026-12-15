import runpy
import unittest
from pathlib import Path

import numpy as np

benchmark = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark-turns.py"))


class BenchmarkPhaseTests(unittest.TestCase):
    def test_frame_offset_adds_silence_without_changing_annotated_delay(self):
        original = benchmark["Case"]("recorded", np.array([.1, -.2], dtype=np.float32),
                                     first_sample=2000, tail_sample=2002, expected_text="好")
        shifted = benchmark["reframe_case"](original, 20)
        np.testing.assert_array_equal(shifted.audio[:320], np.zeros(320))
        np.testing.assert_array_equal(shifted.audio[320:], original.audio)
        self.assertEqual(shifted.audio.dtype, original.audio.dtype)
        self.assertEqual(shifted.first_sample, 2000)
        self.assertEqual(shifted.tail_sample, 2322)
        self.assertEqual(shifted.expected_text, "好")
        self.assertEqual(original.tail_sample, 2002)

    def test_unlabeled_background_still_has_no_tail(self):
        original = benchmark["Case"]("noise", np.zeros(512, dtype=np.float32), background_only=True)
        shifted = benchmark["reframe_case"](original, 32)
        self.assertEqual(len(shifted.audio), 1024)
        self.assertIsNone(shifted.tail_sample)
        self.assertTrue(shifted.background_only)

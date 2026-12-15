import unittest

import numpy as np

from voice_demo import separation_replay
from voice_demo.separation_replay import assemble_target, select_track


class SeparationReplayTests(unittest.TestCase):
    def test_ratio_preserving_gain_keeps_model_output_on_pcm_scale(self):
        mixture = np.array([.12, -.18])
        tracks = np.array([[24., -8.], [4., -24.]])
        calibrated = separation_replay.calibrate_tracks(mixture, tracks)
        self.assertAlmostEqual(np.abs(calibrated).sum(), np.abs(mixture).sum())
        np.testing.assert_allclose(calibrated / tracks, np.full((2, 2), .005))

    def test_silent_mixtures_and_source_peaks_are_safe(self):
        mixture = np.ones(4)
        tracks = np.array([[10., 0., 0., 0.], [2., 0., 0., 0.]])
        calibrated = separation_replay.calibrate_tracks(mixture, tracks)
        self.assertLessEqual(np.abs(calibrated).max(), 32767 / 32768)
        self.assertAlmostEqual(calibrated[0, 0] / calibrated[1, 0], 5.)
        np.testing.assert_array_equal(separation_replay.calibrate_tracks(mixture, np.zeros_like(tracks)), 0)
        np.testing.assert_array_equal(separation_replay.calibrate_tracks(np.zeros_like(mixture), tracks), 0)

    def test_selection_follows_the_reference_when_separator_channels_swap(self):
        self.assertEqual(select_track([.8, .1], minimum=.35, margin=.08), 0)
        self.assertEqual(select_track([.1, .8], minimum=.35, margin=.08), 1)

    def test_ambiguous_and_target_absent_windows_remain_unknown(self):
        for scores in ([.45, .43], [.1, .31], [None, None]):
            with self.subTest(scores=scores):
                self.assertIsNone(select_track(scores, minimum=.35, margin=.08))
        self.assertEqual(select_track([None, .8], minimum=.35, margin=.08), 1)

    def test_overlap_preserves_sample_clock_and_unknown_window_uses_original(self):
        raw = np.full(9, .25, dtype=np.float32)
        isolated = np.full(6, .5, dtype=np.float32)
        target = assemble_target(raw, [(0, isolated), (3, None)], window=6)
        self.assertEqual(len(target), len(raw))
        np.testing.assert_allclose(target[:3], .5)
        np.testing.assert_allclose(target[-3:], .25)
        self.assertTrue(np.all((target[3:6] > .25) & (target[3:6] < .5)))

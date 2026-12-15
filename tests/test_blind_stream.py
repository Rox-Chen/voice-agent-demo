import unittest

import numpy as np

from voice_demo.blind_stream import PrimaryTrack, TrackStitch, calibrate_stream_block


class SeparationFramesTests(unittest.TestCase):
    def test_level_correction_preserves_track_ratio_and_float32(self):
        tracks = np.stack((np.full(512, 4.), np.full(512, -2.))).astype(np.float32)
        clean = calibrate_stream_block(np.full(512, .06, dtype=np.float32), tracks)
        self.assertEqual(clean.dtype, np.float32)
        np.testing.assert_allclose(clean[:, 0], [.04, -.02], atol=1e-6)

    def test_tracks_are_aligned_when_separator_reverses_overlapping_sources(self):
        stream = TrackStitch(32, blend=.5)
        audio = np.arange(1, 97, dtype=np.float32)
        pair = np.stack((audio, -audio))
        first = stream.feed(pair[:, :64])
        second = stream.feed(pair[::-1, 32:])
        np.testing.assert_allclose(np.concatenate((first, second), axis=1), pair[:, :64])

    def test_short_synthesis_overlap_is_added_and_retained(self):
        stream = TrackStitch(4)
        pair = np.ones((2, 8), dtype=np.float32)
        np.testing.assert_array_equal(stream.feed(pair), np.ones((2, 4)))
        np.testing.assert_array_equal(stream.feed(pair), np.full((2, 4), 2))


class PrimaryTrackTests(unittest.TestCase):
    def test_startup_background_does_not_take_turn_and_weak_new_track_stays_locked(self):
        selector = PrimaryTrack()
        for _ in range(25):
            self.assertIsNone(selector.update((.10, 0), (True, False)))
        for _ in range(3):
            decision = selector.update((.10, .02), (True, True))
        self.assertEqual(decision, 1)
        self.assertEqual(selector.update((.35, .002), (True, False)), 1)
        selector.finish_turn()
        self.assertIsNone(selector.update((.35, 0), (True, False)))

    def test_after_initial_quiet_an_isolated_speaker_acquires_a_turn(self):
        selector = PrimaryTrack()
        for _ in range(4):
            self.assertIsNone(selector.update((0, 0), (False, False)))
        for _ in range(3):
            decision = selector.update((.015, 0), (True, False))
        self.assertEqual(decision, 0)

    def test_near_equal_fresh_onsets_remain_unattributed(self):
        selector = PrimaryTrack()
        for _ in range(4):
            selector.update((0, 0), (False, False))
        for _ in range(10):
            self.assertIsNone(selector.update((.020, .019), (True, True)))

import unittest

import numpy as np

from voice_demo.pvad_replay import ReferenceSpan, reference_audio, score_blocks
from voice_demo.streaming_replay import BLOCK, target_observation, validate_target_trace


class TargetReplayTests(unittest.TestCase):
    def test_reference_returns_only_selected_audio(self):
        audio = np.arange(48_000, dtype=np.float32)
        spans = [ReferenceSpan(0, 16_000), ReferenceSpan(24_000, 40_000)]
        reference = reference_audio(audio, spans)
        np.testing.assert_array_equal(reference, np.concatenate((audio[:16_000], audio[24_000:40_000])))

    def test_reference_rejects_overlaps(self):
        with self.assertRaises(ValueError):
            reference_audio(np.zeros(48_000), [ReferenceSpan(0, 32_000), ReferenceSpan(31_999, 48_000)])

    def test_reference_ready_time_and_partial_frames_use_original_clock(self):
        audio = np.arange(BLOCK * 2 + 167, dtype=np.float32)
        model_inputs = []

        def score(hop, speaker, mel, gru):
            model_inputs.append((int(hop[0]), int(hop[-1])))
            return .8, mel, gru

        result = score_blocks(audio, None, score, ready_sample=BLOCK + 7, tail_threshold=.5)
        self.assertEqual(model_inputs[0], (BLOCK + 160, BLOCK + 319))
        self.assertEqual(model_inputs[-1], (BLOCK * 2, BLOCK * 2 + 159))
        self.assertEqual(result, [
            dict(end_sample=BLOCK, score=None, tail_sample=None),
            dict(end_sample=BLOCK * 2, score=.8, tail_sample=BLOCK * 2),
            dict(end_sample=BLOCK * 2 + 167, score=.8, tail_sample=BLOCK * 2 + 160),
        ])

    def test_tail_locates_last_positive_hop_not_block_end(self):
        audio = np.zeros(BLOCK, dtype=np.float32)
        scores = iter([.1, .6, .4] + [.1] * 13)

        def score(_hop, _speaker, mel, gru):
            return next(scores), mel, gru

        self.assertEqual(score_blocks(audio, None, score, ready_sample=0, tail_threshold=.5),
                         [dict(end_sample=BLOCK, score=.6, tail_sample=320)])

    def test_artifact_rejects_swapped_source_or_future_frames(self):
        artifact = dict(audio_sha256="abc", reference_ready_sample=0, frames=[
            dict(end_sample=BLOCK, score=.6, tail_sample=160)
        ])
        self.assertEqual(validate_target_trace(artifact, audio_sha256="abc", sample_count=BLOCK), artifact["frames"])
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate_target_trace(artifact, audio_sha256="other", sample_count=BLOCK)
        artifact["frames"][0]["tail_sample"] = BLOCK + 1
        with self.assertRaisesRegex(ValueError, "tail"):
            validate_target_trace(artifact, audio_sha256="abc", sample_count=BLOCK)

    def test_artifact_rejects_evidence_before_reference_activation(self):
        artifact = dict(audio_sha256="abc", reference_ready_sample=BLOCK, frames=[
            dict(end_sample=BLOCK, score=.6, tail_sample=None)
        ])
        with self.assertRaisesRegex(ValueError, "reference availability"):
            validate_target_trace(artifact, audio_sha256="abc", sample_count=BLOCK)

    def test_unknown_speaker_remains_unknown_between_thresholds(self):
        self.assertIsNone(target_observation(.4, low=.3, high=.5))
        self.assertIsNone(target_observation(None, low=.3, high=.5))
        self.assertTrue(target_observation(.5, low=.3, high=.5))
        self.assertFalse(target_observation(.29, low=.3, high=.5))

import unittest

from voice_demo import diarization_replay


class DiarizationReplayTests(unittest.TestCase):
    def make_trial(self, scores):
        return {
            "samples": 28_800,
            "enrolled_speaker": 1,
            "diarizer_frame_seconds": .1,
            "frames": [
                dict(index=index, received_sample=16_000 + index * 1_600,
                     available_sample=16_160 + index * 1_600, speaker_scores=[.95, score])
                for index, score in enumerate(scores)
            ],
        }

    def test_emits_after_target_disappears_while_another_speaker_continues(self):
        events = diarization_replay.speaker_tail_events(self.make_trial([.7, .7, .7, .27, .29, .31, .3]))
        self.assertEqual(events, [dict(tail_sample=4800, sample=24_000, available_sample=24_160)])

    def test_ambiguous_frames_and_later_target_speech_break_absence(self):
        trial = self.make_trial([.7, .7, .7, .27, .3, .46, .27, .7])
        self.assertEqual(diarization_replay.speaker_tail_events(trial), [])

    def test_other_speaker_alone_does_not_open_a_turn(self):
        self.assertEqual(diarization_replay.speaker_tail_events(self.make_trial([.3] * 7)), [])

    def test_invalid_prediction_cannot_reach_the_endpoint_policy(self):
        trial = self.make_trial([.7] * 4)
        trial["frames"][3]["index"] = 5
        with self.assertRaisesRegex(ValueError, "aligned"):
            diarization_replay.speaker_tail_events(trial)

    def test_shorter_frames_keep_the_same_confirmation_duration(self):
        scores = [.7] * 30 + [.2] * 30
        trial = self.make_trial(scores)
        trial["diarizer_frame_seconds"] = .01
        for frame in trial["frames"]:
            frame["received_sample"] = frame["available_sample"] = 5_120 + frame["index"] * 160
        events = diarization_replay.speaker_tail_events(trial)
        self.assertEqual(events, [dict(tail_sample=4_800, sample=14_560, available_sample=14_560)])

    def test_shorter_absence_does_not_shorten_the_speaker_activity_requirement(self):
        trial = self.make_trial([.7, .7, .2, .2, .7, .7, .7, .2, .2])
        events = diarization_replay.speaker_tail_events(trial, absence_ms=200)
        self.assertEqual(events, [dict(tail_sample=11_200, sample=28_800, available_sample=28_960)])

    def test_chunk_bounds_advance_only_over_audio_actually_observed(self):
        class Processor:
            num_samples_first_audio_chunk = 5_160
            num_samples_per_audio_chunk = 5_520
            num_mel_frames_per_step = 24

            def audio_chunk_start(self, frame):
                return frame * 160 - 256

        chunks = list(diarization_replay.diarizer_chunk_bounds(12_000, Processor()))
        self.assertEqual(chunks, [(0, 0, 5_160), (24, 3_584, 9_104)])

    def test_quiet_recovery_uses_only_already_available_target_evidence(self):
        trial = self.make_trial([.55, .55, .55, .2])
        for index, frame in enumerate(trial["frames"]):
            frame.update(received_sample=2_400 + index * 1_600, available_sample=3_200 + index * 1_600)
        early = dict(sample=6_300, availability_delay_ms=0, cause="vad_confirmed")
        later = dict(sample=6_400, availability_delay_ms=0, cause="vad_confirmed")
        self.assertEqual(diarization_replay.fused_tail_events(trial, [early]), [])
        self.assertEqual(diarization_replay.fused_tail_events(trial, [later]), [
            dict(tail_sample=4_800, sample=6_400, available_sample=6_400, cause="quiet_target_confirmed")
        ])

    def test_quiet_recovery_does_not_duplicate_a_speaker_candidate(self):
        trial = self.make_trial([.7, .7, .7, .2, .2, .2, .2])
        for index, frame in enumerate(trial["frames"]):
            frame.update(received_sample=2_400 + index * 1_600, available_sample=3_200 + index * 1_600)
        vad = dict(sample=6_400, availability_delay_ms=0, cause="vad_confirmed")
        result = diarization_replay.fused_tail_events(trial, [vad])
        self.assertEqual([row["cause"] for row in result], ["quiet_target_confirmed"])

    def test_global_quiet_cannot_submit_a_pure_background_segment(self):
        trial = self.make_trial([.22] * 5)
        vad = dict(sample=22_000, availability_delay_ms=0, cause="vad_confirmed")
        self.assertEqual(diarization_replay.fused_tail_events(trial, [vad]), [])

    def test_observed_global_quiet_requires_semantic_confirmation(self):
        trial = self.make_trial([.7, .7, .7, .2, .2, .2, .2])
        quiet = dict(sample=22_400, queue_ms=0, processing_ms=0, quiet=True)
        self.assertEqual(diarization_replay.fused_tail_events(trial, [], acoustic_states=[quiet]), [])

    def test_continuing_global_speech_allows_target_tail_without_silence(self):
        trial = self.make_trial([.7, .7, .7, .2, .2, .2, .2])
        active = dict(sample=20_800, queue_ms=0, processing_ms=0, quiet=False)
        future = dict(sample=22_400, queue_ms=200, processing_ms=0, quiet=True)
        events = diarization_replay.fused_tail_events(trial, [], acoustic_states=[active, future])
        self.assertEqual([event["cause"] for event in events], ["target_tail"])
        self.assertEqual(diarization_replay.fused_tail_events(trial, [], acoustic_states=[future]), [])

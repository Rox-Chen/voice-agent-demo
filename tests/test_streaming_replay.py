import unittest

from voice_demo.streaming_replay import (
    BLOCK, RATE, Label, TurnFusion, chunks, compare_reports, score_events, wait_for_frame
)


class StreamingReplayTests(unittest.TestCase):
    def test_no_padding_or_dropped_samples(self):
        samples = list(range(BLOCK * 2 + 7))
        frames = list(chunks(samples))
        self.assertEqual([sample for _, frame in frames for sample in frame], samples)
        self.assertEqual([end for end, _ in frames], [BLOCK, BLOCK * 2, BLOCK * 2 + 7])

    def test_realtime_uses_original_sample_clock_even_after_an_overrun(self):
        now = 20.0
        sleeps = []

        def advance(seconds):
            nonlocal now
            sleeps.append(seconds)
            now += seconds

        _, queued = wait_for_frame(20.0, BLOCK, clock=lambda: now, sleep=advance)
        self.assertAlmostEqual(sleeps[0], .16)
        self.assertAlmostEqual(queued, 0.0)
        now = 20.42
        _, queued = wait_for_frame(20.0, BLOCK * 2, clock=lambda: now, sleep=advance)
        self.assertEqual(len(sleeps), 1)
        self.assertAlmostEqual(queued, 100.0)
        _, queued = wait_for_frame(20.0, BLOCK * 3 + RATE // 100, clock=lambda: now, sleep=advance)
        self.assertAlmostEqual(sleeps[-1], .07)
        self.assertAlmostEqual(queued, 0.0)

    def test_realtime_scoring_counts_processing_and_keeps_final_block_attribution(self):
        labels = [Label(0, BLOCK, BLOCK // 2)]
        result = score_events([BLOCK], labels, num_samples=BLOCK, availability_ms={BLOCK: 40})
        self.assertEqual(result["p90_ms"], 120)
        self.assertEqual(result["unmatched"], 0)

    def test_realtime_scoring_counts_a_decision_released_after_three_seconds_as_missed(self):
        result = score_events([BLOCK], [Label(0, BLOCK, 0)], num_samples=BLOCK,
                              availability_ms={BLOCK: 2841})
        self.assertEqual(result["missed"], 1)
        self.assertIsNone(result["p90_ms"])

    def test_vad_can_confirm_but_cannot_submit_an_incomplete_turn(self):
        fusion = TurnFusion()
        self.assertIsNone(fusion.feed("speech", BLOCK))
        self.assertIsNone(fusion.feed("incomplete", BLOCK * 2, quiet=True))
        self.assertEqual(fusion.feed("complete", BLOCK * 3, quiet=True), "vad_confirmed")

    def test_background_cannot_veto_a_target_completion(self):
        fusion = TurnFusion(require_target=True)
        self.assertIsNone(fusion.feed("speech", BLOCK, target=True))
        self.assertIsNone(fusion.feed("complete", BLOCK * 2, target=False))
        self.assertEqual(fusion.feed("speech", BLOCK * 3, target=False), "model_confirmed")
        self.assertIsNone(fusion.feed("complete", BLOCK * 4, target=False))

    def test_target_resumption_cancels_candidate(self):
        fusion = TurnFusion(require_target=True)
        fusion.feed("speech", BLOCK, target=True)
        fusion.feed("complete", BLOCK * 2, target=False)
        self.assertIsNone(fusion.feed("speech", BLOCK * 3, target=True))
        self.assertIsNone(fusion.feed("idle", BLOCK * 4, target=False))

    def test_unknown_target_cannot_confirm_background_completion(self):
        fusion = TurnFusion(require_target=True)
        fusion.feed("speech", BLOCK, target=True)
        fusion.feed("complete", BLOCK * 2)
        self.assertIsNone(fusion.feed("idle", BLOCK * 3))
        self.assertIsNone(fusion.feed("idle", BLOCK * 4, target=False))

    def test_unlabelled_audio_has_no_latency_estimate(self):
        result = score_events([10], [])
        self.assertIsNone(result["p90_ms"])
        self.assertEqual(result["unmatched"], 1)
        self.assertEqual(result["labelled_turns"], 0)

    def test_labels_count_miss_early_false_submit_and_duplicates(self):
        labels = [Label(0, 16000, 8000), Label(16000, 32000, 24000),
                  Label(32000, 48000, None), Label(48000, 64000, 54000)]
        report = score_events([6000, 9000, 34000, 56000], labels)
        self.assertEqual((report["missed"], report["early"], report["background_false"], report["duplicates"]),
                         (1, 1, 1, 1))
        self.assertEqual(report["background_regions"], 1)
        self.assertIsNone(report["p90_ms"])

    def test_terminal_audio_block_is_attributed_to_its_label(self):
        report = score_events([BLOCK], [Label(0, BLOCK, None)], num_samples=BLOCK)
        self.assertEqual((report["background_false"], report["unmatched"]), (1, 0))

    def test_interior_label_boundary_remains_half_open(self):
        report = score_events([BLOCK], [Label(0, BLOCK, None)], num_samples=BLOCK * 2)
        self.assertEqual((report["background_false"], report["unmatched"]), (0, 1))

    def test_version_comparison_requires_same_annotated_audio(self):
        summary = dict(labelled_turns=1, background_regions=0, missed=0,
                       early=0, duplicates=0, p90_ms=500)
        reference = dict(version="v1", model="smart", evaluated_commit="1", reporter_dirty=False,
                         input_sha256=dict(audio="a", labels="l"), summary=summary)
        candidate = dict(reference, version="v2", evaluated_commit="2",
                         summary=dict(summary, p90_ms=350))
        self.assertEqual(compare_reports(reference, candidate)["delta"]["p90_ms"], -150)
        candidate["input_sha256"] = dict(audio="a", labels="other")
        with self.assertRaisesRegex(ValueError, "identical"):
            compare_reports(reference, candidate)

    def test_comparison_scores_old_events_on_the_current_boundaries(self):
        labels = [Label(0, BLOCK, None)]
        old = dict(version="old", model="smart", evaluated_commit="1", reporter_dirty=False,
                   input_sha256=dict(audio="a", labels="l"),
                   input_samples=BLOCK, decisions=[dict(sample=BLOCK)],
                   summary=score_events([BLOCK], labels))
        new = dict(old, version="new", evaluated_commit="2", scoring_protocol="eof-inclusive-v1",
                   summary=score_events([BLOCK], labels, num_samples=BLOCK))
        self.assertEqual(compare_reports(old, new, labels=labels)["delta"]["background_false"], 0)

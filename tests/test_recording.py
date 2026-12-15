import unittest

from voice_demo.call_recording import analyze, browser_holdout_summary, score_browser_holdout, turn_latency
from voice_demo.streaming_replay import Label


class CallAnalysisTests(unittest.TestCase):
    def test_scores_require_human_labels_for_accuracy(self):
        events = [
            {"type": "smart_turn", "id": 2, "score": .91},
            {"type": "smart_turn", "id": 3, "score": .12},
            {"type": "smart_turn", "id": 4, "score": .87},
        ]
        self.assertIsNone(analyze(events)["smart_turn"]["accuracy"])
        result = analyze(events, {2: False, 3: False})["smart_turn"]
        self.assertEqual(result["evaluated"], 2)
        self.assertEqual(result["false_end"], 1)
        self.assertEqual(result["accuracy"], .5)

    def test_turn_latency_keeps_clocks_and_legacy_missing_events_distinct(self):
        events = [
            dict(type="smart_turn", id=1, sample=1600, elapsed_ms=100, score=.99),
            dict(type="smart_turn", id=2, sample=2800, elapsed_ms=175, score=.60, threshold=.7),
            dict(type="smart_turn", id=3, sample=3200, elapsed_ms=200, score=.85, threshold=.7),
            dict(type="smart_turn", id=4, sample=4800, elapsed_ms=300, score=.91),
            dict(type="endpoint", id=5, sample=6400, elapsed_ms=420, action="answer"),
            dict(type="decision", id=6, sample=6400, elapsed_ms=445, action="answer"),
            dict(type="assistant_audio", id=7, sample=9600, elapsed_ms=825, reply_id=1),
            dict(type="first_render", id=8, sample=10000, elapsed_ms=860, reply_id=1, pcm_to_render_ms=12.5),
            dict(type="decision", id=9, sample=12800, elapsed_ms=900, action="clarify"),
            dict(type="assistant_audio", id=10, sample=16000, elapsed_ms=1100, reply_id=2),
        ]
        first, second = turn_latency(events, {"1": .15, "2": .7})
        self.assertEqual(first["smart_turn_event_id"], 3)
        self.assertEqual([check["event_id"] for check in first["smart_turn_checks_after_tail"]], [2, 3, 4])
        self.assertEqual(first["smart_turn_checks_after_tail"][0]["threshold"], .7)
        self.assertEqual(first["smart_turn_checks_after_tail"][0]["check_to_submit_ms"], 270)
        self.assertEqual(first["tail_to_smart_turn_audio_ms"], 50)
        self.assertEqual(first["tail_to_endpoint_audio_ms"], 250)
        self.assertEqual(first["tail_to_submit_audio_ms"], 250)
        self.assertEqual(first["smart_turn_to_submit_audio_ms"], 200)
        self.assertEqual(first["smart_turn_to_submit_ms"], 245)
        self.assertEqual(first["endpoint_to_submit_ms"], 25)
        self.assertEqual(first["submit_to_audio_ready_ms"], 380)
        self.assertEqual(first["audio_ready_to_first_render_ack_ms"], 35)
        self.assertEqual(first["submit_to_first_render_ack_ms"], 415)
        self.assertEqual(first["browser_pcm_to_first_render_ms"], 12.5)
        self.assertIsNone(second["submit_to_first_render_ack_ms"])
        self.assertIsNone(first["tail_to_first_render_audio_ms"])
        self.assertIsNone(second["endpoint_to_submit_ms"])
        self.assertIsNone(second["smart_turn_event_id"])
        self.assertEqual(second["reply_id"], 2)

    def test_browser_render_aligns_to_the_recorded_capture_clock(self):
        first_clock = dict(type="capture_clock", id=0, sample=1600, context_frame=4800, context_rate=48000)
        events = [
            first_clock,
            dict(type="decision", id=1, sample=3200, elapsed_ms=300, action="answer"),
            dict(type="assistant_audio", id=2, sample=9600, elapsed_ms=825, reply_id=1),
            dict(type="capture_clock", id=3, sample=9600, context_frame=28800, context_rate=48000),
            dict(type="first_render", id=4, sample=10000, elapsed_ms=860, reply_id=1, pcm_to_render_ms=12.5,
                 context_frame=30600, context_rate=48000),
            dict(type="capture_clock", id=5, sample=11200, context_frame=33600, context_rate=48000),
        ]
        summary, = turn_latency(events, {"1": .15})
        self.assertEqual(summary["first_render_sample"], 10200)
        self.assertEqual(summary["tail_to_first_render_audio_ms"], 487.5)

        variants = (events[:-1], events[:-1] + [dict(type="gap", sample=10500), events[-1]],
                    events[:-1] + [dict(events[-1], context_frame=34800)])
        for variant in variants:
            summary, = turn_latency(variant, {"1": .15})
            self.assertIsNone(summary["first_render_sample"])
            self.assertIsNone(summary["tail_to_first_render_audio_ms"])

        # The render position is still valid after a gap, but the interval from the tail is not.
        with_gap = events[:2] + [dict(type="gap", sample=7000)] + events[2:]
        summary, = turn_latency(with_gap, {"1": .15})
        self.assertEqual(summary["first_render_sample"], 10200)
        self.assertIsNone(summary["tail_to_first_render_audio_ms"])

    def test_turn_latency_does_not_transfer_checks_or_replies_across_decisions(self):
        events = [
            dict(type="smart_turn", id=1, sample=3200, elapsed_ms=200, score=.89),
            dict(type="gap", id=2, sample=4000, elapsed_ms=300),
            dict(type="decision", id=3, sample=6400, elapsed_ms=420, action="answer"),
            dict(type="decision", id=4, sample=9600, elapsed_ms=620, action="clarify"),
            dict(type="assistant_audio", id=5, sample=11200, elapsed_ms=900, reply_id=1),
            dict(type="decision", id=6, sample=12800, elapsed_ms=910, action="drop"),
        ]
        failed, clarified = turn_latency(events, {"1": .75})
        self.assertIsNone(failed["reply_id"])
        self.assertIsNone(failed["submit_to_audio_ready_ms"])
        self.assertEqual(clarified["action"], "clarify")
        self.assertIsNone(clarified["smart_turn_event_id"])
        self.assertEqual(clarified["tail_to_submit_audio_ms"], -150)
        for invalid in ({"2": .4}, {"1": True}, {"1": float("inf")}, {"1": -.1}, []):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                turn_latency(events, invalid)

    def test_first_browser_pcm_is_aligned_without_a_render_or_completed_reply(self):
        events = [
            dict(type="capture_clock", sample=1600, context_frame=4800, context_rate=48000),
            dict(type="decision", id=1, sample=3200, elapsed_ms=300, action="answer", reply_id=1),
            dict(type="first_reply_pcm", sample=8000, elapsed_ms=820, reply_id=1),
            dict(type="capture_clock", sample=9600, context_frame=28800, context_rate=48000),
            dict(type="browser_first_pcm", sample=9600, elapsed_ms=850, reply_id=1,
                 context_frame=30600, context_rate=48000),
            dict(type="reply_interrupted", sample=10240, elapsed_ms=870, reply_id=1),
            dict(type="capture_clock", sample=11200, context_frame=33600, context_rate=48000),
        ]
        summary, = turn_latency(events, {"1": .15})
        self.assertEqual(summary["browser_first_pcm_sample"], 10200)
        self.assertEqual(summary["tail_to_browser_first_pcm_audio_ms"], 487.5)
        self.assertEqual(summary["browser_first_pcm_status"], "aligned")
        self.assertIsNone(summary["first_render_sample"])
        self.assertEqual(summary["submit_to_first_pcm_ms"], 520)

        missing_ack = events[:4] + events[5:]
        across_gap = events[:2] + [dict(type="gap", sample=7000)] + events[2:]
        invalid_rate = events[:4] + [dict(events[4], context_rate=44100)] + events[5:]
        for variant, status in (
            (missing_ack, "browser_receipt_missing"),
            (across_gap, "capture_segment_mismatch"),
            (invalid_rate, "clock_unaligned"),
        ):
            with self.subTest(status=status):
                summary, = turn_latency(variant, {"1": .15})
                self.assertEqual(summary["browser_first_pcm_status"], status)
                self.assertIsNone(summary["tail_to_browser_first_pcm_audio_ms"])

    def test_holdout_scores_the_labelled_turn_even_when_no_request_was_sent(self):
        events = [
            dict(type="capture_clock", sample=0, context_frame=0, context_rate=48000),
            dict(type="llm_request", sample=3000, reply_id=1),
            dict(type="first_reply_pcm", sample=3500, reply_id=1),
            dict(type="browser_first_pcm", sample=4000, reply_id=1, context_frame=12000, context_rate=48000),
            dict(type="llm_request", sample=4500, reply_id=2),
            dict(type="first_render", sample=17000, reply_id=3, context_frame=51000, context_rate=48000),
            dict(type="capture_clock", sample=32000, context_frame=96000, context_rate=48000),
        ]
        labels = [Label(0, 16000, 2400), Label(16000, 32000, 17000)]
        first, second = score_browser_holdout(events, labels, num_samples=32000)
        self.assertEqual(first["tail_to_browser_first_pcm_audio_ms"], 100)
        self.assertEqual(first["llm_requests"], 2)
        self.assertEqual(second["browser_first_pcm_status"], "llm_request_missing")
        summary = browser_holdout_summary([first, second])
        self.assertEqual((summary["turns"], summary["aligned"], summary["alignment_rate"]), (2, 1, .5))
        self.assertIsNone(summary["p90_ms"])
        paired = browser_holdout_summary([first] * 9 + [second])
        self.assertEqual((paired["p90_ms"], paired["alignment_rate"]), (100, .9))

class ManualHoldoutTests(unittest.TestCase):
    def test_holdout_does_not_score_early_or_late_replies_as_aligned(self):
        clocks = [dict(type="capture_clock", sample=0, context_frame=0, context_rate=48000),
                  dict(type="capture_clock", sample=64000, context_frame=192000, context_rate=48000)]
        for submitted, received, status in (
                (1919, 3500, "llm_request_early"),
                (1920, 3199, "browser_pcm_before_tail"),
                (51201, 52000, "llm_request_late")):
            with self.subTest(status=status):
                events = clocks[:1] + [
                    dict(type="llm_request", sample=submitted, reply_id=1),
                    dict(type="browser_first_pcm", reply_id=1, context_frame=3*received, context_rate=48000),
                ] + clocks[1:]
                turn, = score_browser_holdout(events, [Label(0, 64000, 3200)], num_samples=64000)
                self.assertEqual(turn["browser_first_pcm_status"], status)
                self.assertIsNone(turn["tail_to_browser_first_pcm_audio_ms"])
                self.assertEqual(turn["llm_requests"], 1)
                self.assertIsNone(browser_holdout_summary([turn])["p90_ms"])

    def test_explicit_submission_does_not_pass_automatic_acceptance(self):
        from voice_demo.streaming_replay import Label

        rows = score_browser_holdout(
            [dict(type="llm_request", sample=3000, reply_id=1, submission_source="manual")],
            [Label(start_sample=0, end_sample=16000, tail_sample=2400)], num_samples=16000)
        self.assertEqual(rows[0]["llm_requests"], 0)
        self.assertEqual(rows[0]["browser_first_pcm_status"], "llm_request_missing")

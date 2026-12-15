import unittest
from concurrent.futures import Future

from voice_demo.policy import Decision, FusionPolicy
from voice_demo.semantic import SemanticTracker


class FusionPolicyTests(unittest.TestCase):
    def test_incomplete_text_vetoes_high_audio_and_clarifies_on_timeout(self):
        policy = FusionPolicy()
        self.assertIs(policy.choose(.96, .08, 960), Decision.WAIT)
        self.assertIs(policy.choose(.96, .08, 2016), Decision.CLARIFY)

    def test_agreement_can_commit_but_low_audio_needs_more_silence(self):
        policy = FusionPolicy()
        self.assertIs(policy.choose(.88, .95, 224), Decision.WAIT)
        self.assertIs(policy.choose(.88, .95, 256), Decision.ANSWER)
        self.assertIs(policy.choose(.22, .95, 896), Decision.WAIT)
        self.assertIs(policy.choose(.22, .95, 928), Decision.ANSWER)

    def test_unavailable_result_cannot_authorize_an_answer(self):
        policy = FusionPolicy()
        self.assertIs(policy.choose(.98, None, 928), Decision.WAIT)
        self.assertIs(policy.choose(.98, None, 2016), Decision.CLARIFY)

    def test_ambiguous_semantic_score_waits_through_hesitation(self):
        policy = FusionPolicy()
        self.assertIs(policy.choose(.96, .72, 768), Decision.WAIT)
        self.assertIs(policy.choose(.96, .72, 896), Decision.WAIT)
        self.assertIs(policy.choose(.96, .72, 928), Decision.ANSWER)

    def test_uncertain_confirmation_respects_setting_and_the_minimum(self):
        cautious = FusionPolicy(confirmation_ms=1100)
        self.assertIs(cautious.choose(.96, .72, 1088), Decision.WAIT)
        self.assertIs(cautious.choose(.96, .72, 1120), Decision.ANSWER)
        self.assertIs(cautious.choose(.96, .95, 256), Decision.ANSWER)
        short = FusionPolicy(confirmation_ms=320)
        self.assertIs(short.choose(.96, .72, 736), Decision.WAIT)
        self.assertIs(short.choose(.96, .72, 768), Decision.ANSWER)

    def test_low_score_setting_does_not_bypass_the_long_turn_guard(self):
        policy = FusionPolicy(confirmation_ms=320)
        self.assertIs(policy.choose(.99, .99, 672, long_turn=True), Decision.WAIT)
        self.assertIs(policy.choose(.99, .99, 704, long_turn=True), Decision.ANSWER)

    def test_sparse_background_does_not_commit_even_with_two_high_scores(self):
        policy = FusionPolicy()
        self.assertIs(policy.choose(.99, .99, 768, sparse_speech=True), Decision.WAIT)
        self.assertIs(policy.choose(.99, .99, 928, sparse_speech=True), Decision.DROP)


class SemanticTrackerTests(unittest.TestCase):
    def test_obsolete_results_are_ignored_and_only_latest_revision_is_queued(self):
        queued = []

        def submit(score, text):
            future = Future()
            queued.append((text, future))
            return future

        tracker = SemanticTracker(lambda text: .9, submit=submit)
        tracker.observe("帮我订个会议", 1000)
        tracker.observe("帮我订个会议时间", 2500)
        tracker.observe("帮我订个会议时间改到", 3000)
        queued[0][1].set_result(.99)
        self.assertIsNone(tracker.usable_score(3000, 500))
        self.assertEqual([row[0] for row in queued], ["帮我订个会议", "帮我订个会议时间改到"])
        queued[1][1].set_result(.05)
        self.assertEqual(tracker.usable_score(3200, 500), .05)
        self.assertIsNone(tracker.usable_score(4000, 500))

    def test_reset_cannot_reuse_result_from_the_previous_turn(self):
        tracker = SemanticTracker(lambda text: .9)
        tracker.observe("你好", 1000)
        self.assertEqual(tracker.usable_score(1000, 500), .9)
        tracker.reset()
        self.assertIsNone(tracker.usable_score(1000, 500))

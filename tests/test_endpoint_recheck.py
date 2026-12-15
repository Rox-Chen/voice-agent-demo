import unittest

from voice_demo.streaming_replay import RATE, EndpointRecheck


def sample(ms):
    return ms * RATE // 1000


class EndpointRecheckTests(unittest.TestCase):
    def setUp(self):
        self.policy = EndpointRecheck(hold_samples=sample(480))

    def feed(self, time, *, candidate=False, active=False, complete=False, speaking=False):
        return self.policy.feed(sample(time), candidate=candidate, active=active, complete=complete, speaking=speaking)

    def test_unblocked_candidate_keeps_original_timing(self):
        self.assertEqual(self.feed(160, candidate=True), "immediate")
        self.assertIsNone(self.feed(320, complete=True))

    def test_fresh_completion_unblocks_at_observation_time(self):
        self.assertIsNone(self.feed(160, candidate=True, active=True))
        self.assertIsNone(self.feed(240, active=True, complete=True))
        self.assertIsNone(self.feed(320))
        self.assertEqual(self.feed(480, complete=True), "rechecked")
        self.assertIsNone(self.feed(640, complete=True))

    def test_continuation_cancels_previous_completion(self):
        self.assertIsNone(self.feed(160, candidate=True, active=True))
        self.assertIsNone(self.feed(320, speaking=True))
        self.assertIsNone(self.feed(480, complete=True))
        self.assertEqual(self.feed(640, candidate=True), "immediate")

    def test_candidate_cannot_extend_the_original_deadline(self):
        self.assertIsNone(self.feed(160, candidate=True, active=True))
        self.assertIsNone(self.feed(480, candidate=True, active=True))
        self.assertIsNone(self.feed(641, complete=True))

    def test_fresh_completion_at_deadline_is_allowed(self):
        self.assertIsNone(self.feed(160, candidate=True, active=True))
        self.assertEqual(self.feed(640, complete=True), "rechecked")

    def test_activity_only_control_can_recheck_without_completion(self):
        policy = EndpointRecheck(hold_samples=sample(480), require_completion=False)
        self.assertIsNone(policy.feed(sample(160), candidate=True, active=True, complete=False, speaking=False))
        self.assertEqual(policy.feed(sample(320), candidate=False, active=False, complete=False, speaking=False),
                         "rechecked")

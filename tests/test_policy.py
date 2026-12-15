import unittest

from voice_demo.policy import Decision, choose


class TurnPolicyTests(unittest.TestCase):
    def test_high_audio_score_commits_after_minimum_pause(self):
        self.assertEqual(choose(.9, 224), Decision.WAIT)
        self.assertEqual(choose(.5, 256), Decision.ANSWER)

    def test_low_audio_score_uses_silence_fallback(self):
        self.assertEqual(choose(.249, 896), Decision.WAIT)
        self.assertEqual(choose(.249, 928), Decision.ANSWER)

    def test_legacy_profile_uses_the_audio_policy(self):
        self.assertEqual(choose(.86, 256, profile="hybrid-turn"), Decision.ANSWER)

    def test_comparison_profiles_keep_their_silence_thresholds(self):
        self.assertEqual(choose(None, 576, profile="fixed-vad"), Decision.WAIT)
        self.assertEqual(choose(None, 608, profile="fixed-vad"), Decision.ANSWER)
        self.assertEqual(choose(.1, 928, profile="smart-turn"), Decision.WAIT)
        self.assertEqual(choose(.1, 2000, profile="smart-turn"), Decision.ANSWER)


if __name__ == "__main__":
    unittest.main()

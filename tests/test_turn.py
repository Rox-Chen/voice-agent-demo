import unittest

import numpy as np

from voice_demo.policy import Decision, FusionPolicy
from voice_demo.turn import BLOCK, DurationGate, InterruptDetector, TurnEngine


class ForegroundTests(unittest.TestCase):
    def test_quieter_background_does_not_extend_an_active_turn(self):
        gate = DurationGate(min_rms=.012, noise_ratio=3)
        self.assertTrue(gate.accepts(.9, .030))
        for _ in range(10):
            self.assertFalse(gate.accepts(.95, .006))

    def test_environment_noise_without_speech_never_opens_a_turn(self):
        gate = DurationGate()
        self.assertFalse(gate.accepts(.08, .2))


class FakeModels:
    def __init__(self, scores, final_text):
        self.scores = iter(scores)
        self.final_text = final_text
        self.finish_calls = 0

    def vad(self):
        return self

    def reset(self):
        pass

    def score(self, block):
        return float(np.any(block))

    def asr(self):
        return self

    def feed(self, samples):
        return ""

    def finish(self):
        self.finish_calls += 1
        return self.final_text

    def smart_score(self, audio):
        return next(self.scores)


class AudioEndpointTests(unittest.TestCase):
    speech = np.full(BLOCK, .03, dtype=np.float32)
    quiet = np.zeros(BLOCK, dtype=np.float32)

    def test_interrupt_requires_intent_and_keeps_the_onset(self):
        class IntentModels(FakeModels):
            def feed(self, samples):
                return self.final_text

        detector = InterruptDetector(IntentModels([], '请听从工作人员指挥'))
        for _ in range(24):
            self.assertIsNone(detector.feed(self.speech))

        detector = InterruptDetector(IntentModels([], '等一下我想改个时间'))
        for _ in range(8):
            self.assertIsNone(detector.feed(self.speech))
        decision = None
        for _ in range(20):
            decision = detector.feed(self.speech)
            if decision is not None:
                break
        self.assertIsNotNone(decision)
        self.assertIn('等一下', decision.text)
        self.assertGreater(len(decision.frames), 8)
        np.testing.assert_array_equal(decision.frames[0], self.speech)

    def test_a_phrase_spoken_by_the_assistant_does_not_trigger_from_echo(self):
        class EchoModels(FakeModels):
            def feed(self, samples):
                return '等一下'

        detector = InterruptDetector(EchoModels([], '等一下'))
        for _ in range(24):
            self.assertIsNone(detector.feed(self.speech, playback_text='请等一下，我帮你找找。'))

    def test_interrupt_recognizes_a_direct_polite_stop_request(self):
        self.assertTrue(InterruptDetector._matches("你再等一等，我想补充。", "我建议周末去公园。"))
        self.assertFalse(InterruptDetector._matches("到站请等一等，先下后上。", "我建议周末去公园。"))
        self.assertFalse(InterruptDetector._matches("你再等一等。", "你再等一等，我查一下。"))

    def test_cloud_llm_requires_both_vad_pause_and_smart_turn(self):
        engine = TurnEngine(FakeModels([.2, .2], '尚未说完'), 'fusion',
                            semantic_scorer=lambda text: .96, require_acoustic_end=True)
        for _ in range(20):
            self.assertFalse(any(event.action is Decision.ANSWER for event in engine.feed(self.speech)))
        for _ in range(62):
            self.assertFalse(any(event.action is Decision.ANSWER for event in engine.feed(self.quiet)))
        self.assertEqual(engine.feed(self.quiet)[-1].action, Decision.CLARIFY)

    def test_cloud_llm_is_released_after_vad_pause_and_positive_smart_turn(self):
        engine = TurnEngine(FakeModels([.9], '说完了'), require_acoustic_end=True)
        for _ in range(3):
            engine.feed(self.speech)
        for _ in range(7):
            self.assertEqual(engine.feed(self.quiet), [])
        self.assertEqual(engine.feed(self.quiet)[-1].action, Decision.ANSWER)

    def test_cloud_audio_tap_starts_only_at_local_onset(self):
        sent = []
        engine = TurnEngine(FakeModels([.86], '用户请求'), asr_audio=sent.append)
        for _ in range(10):
            engine.feed(self.quiet)
        self.assertEqual(sent, [])
        for _ in range(3):
            engine.feed(self.speech)
        self.assertEqual(len(sent[0]), 8 * BLOCK * 2)
        for _ in range(8):
            events = engine.feed(self.quiet)
        self.assertEqual(events[-1].finalize().text, '用户请求')
        self.assertEqual(len(sent), 9)

    def test_endpoint_is_emitted_before_any_transcript_is_available(self):
        models = FakeModels([.86], "如果明天下雨的话")
        engine = TurnEngine(models)
        for _ in range(3):
            engine.feed(self.speech)
        for _ in range(7):
            self.assertEqual(engine.feed(self.quiet), [])

        events = engine.feed(self.quiet)
        self.assertEqual(len(events), 2)
        score_event, endpoint = events
        self.assertEqual(score_event.action, Decision.WAIT)
        self.assertEqual(score_event.audio_threshold, .5)
        self.assertEqual(endpoint.action, Decision.ANSWER)
        self.assertEqual(endpoint.silence_ms, 256)
        self.assertEqual(models.finish_calls, 0)
        final = endpoint.finalize()
        self.assertEqual(final.action, Decision.ANSWER)
        self.assertEqual(final.text, "如果明天下雨的话")

    def test_empty_final_transcript_drops_the_finished_audio_turn(self):
        models = FakeModels([.98], "")
        engine = TurnEngine(models)
        for _ in range(3):
            engine.feed(self.speech)
        for _ in range(8):
            events = engine.feed(self.quiet)
        endpoint = events[-1]
        self.assertEqual(endpoint.action, Decision.ANSWER)
        self.assertEqual(endpoint.finalize().action, Decision.DROP)

    def test_continued_speech_rechecks_after_low_score(self):
        engine = TurnEngine(FakeModels([.02, .89], "继续说的内容"))
        for _ in range(3):
            engine.feed(self.speech)
        for _ in range(20):
            events = engine.feed(self.quiet)
            self.assertTrue(all(event.action is Decision.WAIT for event in events))
        engine.feed(self.speech)
        for _ in range(8):
            events = engine.feed(self.quiet)
        self.assertEqual(events[-1].action, Decision.ANSWER)
        self.assertEqual(events[-1].score, .89)

    def test_high_score_during_a_pause_in_a_long_turn_can_be_revoked(self):
        engine = TurnEngine(FakeModels([.96, .92], "完整的一轮"))
        for _ in range(55):
            engine.feed(self.speech)
        for _ in range(21):
            self.assertTrue(all(event.action is Decision.WAIT for event in engine.feed(self.quiet)))
        engine.feed(self.speech)
        for _ in range(24):
            events = engine.feed(self.quiet)
        self.assertEqual(events[-1].action, Decision.ANSWER)
        self.assertEqual(events[-1].score, .92)

    def test_weak_speech_does_not_take_the_fast_path(self):
        engine = TurnEngine(FakeModels([.96], "轻声"))
        for _ in range(3):
            engine.feed(self.speech * .3)
        for _ in range(8):
            events = engine.feed(self.quiet)
        self.assertEqual([event.action for event in events], [Decision.WAIT])

    def test_fusion_checks_the_asr_revision_from_the_decision_frame(self):
        class RevisingASR(FakeModels):
            feeds = 0

            def feed(self, samples):
                self.feeds += 1
                return "帮我订个会议" if self.feeds < 9 else "帮我订个会议在"

        engine = TurnEngine(RevisingASR([.97], ""), "fusion",
                            semantic_scorer=lambda text: .94 if not text.endswith("在") else .09)
        for _ in range(3):
            engine.feed(self.speech)
        for _ in range(7):
            engine.feed(self.quiet)
        events = engine.feed(self.quiet)
        self.assertTrue(all(event.action is Decision.WAIT for event in events))
        self.assertEqual(events[-1].semantic_state, "incomplete")

    def test_fusion_recovers_text_that_first_appears_during_finalization(self):
        engine = TurnEngine(FakeModels([.97], "你好"), "fusion", semantic_scorer=lambda text: .9)
        for _ in range(3):
            engine.feed(self.speech)
        for _ in range(63):
            events = engine.feed(self.quiet)
        self.assertEqual(events[-1].action, Decision.CLARIFY)
        self.assertEqual(events[-1].finalize().text, "你好")

    def test_fusion_score_event_carries_the_configured_threshold(self):
        engine = TurnEngine(FakeModels([.40], "你好"), "fusion",
                            semantic_scorer=lambda text: .95,
                            fusion_policy=FusionPolicy(audio_threshold=.29))
        for _ in range(3):
            engine.feed(self.speech)
        for _ in range(8):
            events = engine.feed(self.quiet)
        score_event, = [event for event in events if event.score is not None]
        self.assertEqual(score_event.score, .40)
        self.assertEqual(score_event.audio_threshold, .29)

import unittest
from concurrent.futures import Future

from voice_demo.speaker_segments import CONTINUATION_SAMPLES, SentenceTurn, SpeakerSegments


class SpeakerSegmentsTests(unittest.TestCase):
    def test_background_can_continue_across_two_target_segments(self):
        tracker = SpeakerSegments()
        for _ in range(60):
            self.assertIsNone(tracker.update([.95, .05]))
        for _ in range(30):
            self.assertIsNone(tracker.update([.95, .85]))
        self.assertEqual(tracker.target, 1)
        boundaries = []
        for scores in [[.95, .05]] * 20 + [[.95, .8]] * 30 + [[.95, .05]] * 20:
            boundary = tracker.update(scores)
            if boundary is not None:
                boundaries.append(boundary)
        self.assertEqual(boundaries, [90 * 160, 140 * 160])

    def test_pure_broadcast_and_simultaneous_onsets_remain_unattributed(self):
        for scores in ([.95, .05], [.95, .8]):
            tracker = SpeakerSegments()
            for pair in [scores] * 100 + [[.05, .05]] * 50:
                self.assertIsNone(tracker.update(pair))
            self.assertIsNone(tracker.target)

    def test_ambiguous_target_cannot_create_a_tail(self):
        tracker = SpeakerSegments()
        for scores in [[.95, .05]] * 60 + [[.9, .9]] * 30:
            tracker.update(scores)
        for _ in range(50):
            self.assertIsNone(tracker.update([.94, .45]))

    def test_clear_target_absence_shortens_only_with_strong_other_speech(self):
        evidence = (
            ("clear_target_absence", [[.95, .05]] * 16),
            ("weak_target_evidence", [[.95, .25]] * 20),
            ("no_strong_background", [[.79, .05]] * 20),
            ("interrupted_clear_absence", [[.95, .05]] * 8 + [[.95, .25]] + [[.95, .05]] * 11),
        )
        for condition, frames in evidence:
            with self.subTest(condition=condition):
                tracker = SpeakerSegments()
                for row in [[.95, .01]] * 60 + [[.95, .85]] * 30:
                    self.assertIsNone(tracker.update(row))
                tail = tracker.sample
                for scores in frames[:-1]:
                    self.assertIsNone(tracker.update(scores))
                self.assertEqual(tracker.update(frames[-1]), tail)

    def test_preference_expires_and_unconfirmed_tracking_resumes(self):
        tracker = SpeakerSegments()
        tracker.prefer(0)
        for _ in range(1500):
            self.assertIsNone(tracker.update([.05, .99]))
        self.assertIsNone(tracker.preferred_slot)
        for _ in range(20):
            tracker.update([.85, .99])
        self.assertEqual(tracker.target, 0)

    def test_two_finals_one_completed_turn_and_stale_results_do_not_commit(self):
        gate = SentenceTurn(lambda text: .99 if text.endswith("天气") else .01)
        self.assertIsNone(gate.accept("帮我查一下", continued=False))
        self.assertIsNone(gate.accept("北京的天气。", continued=True))
        self.assertEqual(gate.accept("明天的天气。", continued=False),
                         "帮我查一下北京的天气。明天的天气。")
        self.assertIsNone(gate.accept("", continued=False))


class SegmentCallTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def immediate_semantic(score, text):
        result = Future()
        result.set_result(score(text))
        return result

    async def test_resumed_speech_after_early_asr_seal_is_submitted_together(self):
        import asyncio
        from types import SimpleNamespace

        import numpy as np

        from voice_demo.speaker_segments import SegmentCall

        model = SimpleNamespace(frame_samples=160, scores=[.95, .01])
        model.feed = lambda _: [model.scores]
        pcm = np.zeros(160, dtype=np.float32)
        segments, answers = [], []

        def finish_segment():
            text = ("帮我查天气。", "另外看看降雨。")
            final = asyncio.get_running_loop().create_future()
            final.set_result(text[len(segments)])
            segments.append(final.result())
            return final

        async def close():
            pass

        recognizer = SimpleNamespace(feed_nowait=lambda _: None, finish_segment=finish_segment, close=close)
        call = SegmentCall(model, recognizer, lambda _: 1.0, submit_semantic=self.immediate_semantic)

        async def feed(scores, count):
            model.scores = scores
            for _ in range(count):
                if text := await call.feed(pcm):
                    answers.append(text)

        try:
            await feed([.95, .01], 60)
            await feed([.95, .90], 30)
            await feed([.95, .01], 19)
            self.assertEqual(segments, ["帮我查天气。"])
            self.assertEqual(answers, [])
            await feed([.95, .90], 30)
            await feed([.95, .01], 80)
            self.assertEqual(answers, ["帮我查天气。另外看看降雨。"])
            self.assertEqual(len(segments), 2)
        finally:
            await call.close()

    async def test_scores_ready_final_during_the_speaker_confirmation_window(self):
        import asyncio
        from types import SimpleNamespace

        from voice_demo.speaker_segments import CONFIRMATION_SAMPLES, SegmentCall

        scored = []

        def score(text):
            scored.append(text)
            return 1.0

        call = SegmentCall(SimpleNamespace(frame_samples=160), None, score,
                           submit_semantic=self.immediate_semantic)
        final = asyncio.get_running_loop().create_future()
        final.set_result("帮我查天气。")
        call.pending.append((call.tracker.revision, final))

        self.assertIsNone(call._finals())
        self.assertEqual(scored, ["帮我查天气"])
        call.tracker.sample += CONFIRMATION_SAMPLES - 160
        self.assertIsNone(call._finals())
        call.tracker.sample += 160
        call.received_sample += CONTINUATION_SAMPLES - 160
        self.assertIsNone(call._finals())
        call.received_sample += 160
        self.assertEqual(call._finals(), "帮我查天气。")
        self.assertEqual(scored, ["帮我查天气"])

    async def test_scores_combined_finals_only_once_the_earlier_segment_is_ready(self):
        import asyncio
        from types import SimpleNamespace

        from voice_demo.speaker_segments import CONFIRMATION_SAMPLES, SegmentCall

        scored = []

        def score(text):
            scored.append(text)
            return 1.0

        call = SegmentCall(SimpleNamespace(frame_samples=160), None, score,
                           submit_semantic=self.immediate_semantic)
        call.tracker.revision = 2
        loop = asyncio.get_running_loop()
        prefix, suffix = loop.create_future(), loop.create_future()
        call.pending.extend(((1, prefix), (2, suffix)))

        suffix.set_result("另外帮我看降雨。")
        self.assertIsNone(call._finals())
        self.assertEqual(scored, [])
        call.tracker.sample += 160
        prefix.set_result("帮我查天气。")
        self.assertIsNone(call._finals())
        self.assertEqual(scored, ["帮我查天气。另外帮我看降雨"])

        call.tracker.sample += CONFIRMATION_SAMPLES
        call.received_sample += CONTINUATION_SAMPLES
        self.assertEqual(call._finals(), "帮我查天气。另外帮我看降雨。")
        self.assertEqual(scored, ["帮我查天气。另外帮我看降雨"])

    async def test_does_not_score_a_later_segment_when_the_prefix_failed(self):
        import asyncio
        from types import SimpleNamespace

        from voice_demo.speaker_segments import CONFIRMATION_SAMPLES, SegmentCall

        call = SegmentCall(SimpleNamespace(frame_samples=160), None, self.fail,
                           submit_semantic=self.immediate_semantic)
        call.tracker.revision = 2
        loop = asyncio.get_running_loop()
        prefix, suffix = loop.create_future(), loop.create_future()
        prefix.set_result(None)
        suffix.set_result("另外帮我看降雨。")
        call.pending.extend(((1, prefix), (2, suffix)))

        self.assertIsNone(call._finals())
        call.tracker.sample += CONFIRMATION_SAMPLES
        call.received_sample += CONTINUATION_SAMPLES
        self.assertIsNone(call._finals())
        self.assertTrue(call.failed)

    async def test_semantic_scoring_keeps_reading_and_discards_result_after_resumed_speech(self):
        import asyncio
        from threading import Event
        from types import SimpleNamespace

        import numpy as np

        from voice_demo.speaker_segments import SegmentCall

        started, release = Event(), Event()
        scored = []

        def classify(text):
            scored.append(text)
            if len(scored) == 1:
                started.set()
                release.wait(2)
            return 1.0

        model = SimpleNamespace(frame_samples=160, scores=[.01, .01])
        model.feed = lambda _: [model.scores]

        def finish_segment():
            final = asyncio.get_running_loop().create_future()
            final.set_result("另外帮我看降雨。")
            return final

        async def close():
            pass

        recognizer = SimpleNamespace(feed_nowait=lambda _: None, finish_segment=finish_segment, close=close)
        call = SegmentCall(model, recognizer, classify)
        call.tracker.target = 0
        call.tracker.runs = [0, 0]
        ready = asyncio.get_running_loop().create_future()
        ready.set_result("帮我查天气。")
        call.pending.append((call.tracker.revision, ready))
        pcm = np.zeros(160, np.float32)
        first = asyncio.create_task(call.feed(pcm))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            self.assertIsNone(await asyncio.wait_for(asyncio.shield(first), .5))
            model.scores = [.95, .01]
            self.assertIsNone(await call.feed(pcm))
            release.set()
            model.scores = [.01, .01]
            answers = [answer for _ in range(60) if (answer := await call.feed(pcm))]
            self.assertEqual(answers, ["帮我查天气。另外帮我看降雨。"])
            self.assertEqual(scored, ["帮我查天气", "帮我查天气。另外帮我看降雨"])
        finally:
            release.set()
            await first
            await call.close()

    async def test_two_finals_already_ready_share_fresh_speaker_evidence(self):
        import asyncio
        from types import SimpleNamespace

        from voice_demo.speaker_segments import CONFIRMATION_SAMPLES, SegmentCall

        call = SegmentCall(SimpleNamespace(frame_samples=160), None, lambda _: 1.0,
                           submit_semantic=self.immediate_semantic)
        call.tracker.revision = 2
        for revision, text in enumerate(("帮我查天气。", "再看周五降雨。"), 1):
            ready = asyncio.get_running_loop().create_future()
            ready.set_result(text)
            call.pending.append((revision, ready))

        self.assertIsNone(call._finals())
        call.tracker.sample += CONFIRMATION_SAMPLES - 160
        self.assertIsNone(call._finals())
        call.tracker.sample += 160
        call.received_sample += CONTINUATION_SAMPLES
        self.assertEqual(call._finals(), "帮我查天气。再看周五降雨。")
        self.assertIsNone(call._finals())

    async def test_later_final_still_needs_its_own_fresh_speaker_evidence(self):
        import asyncio
        from types import SimpleNamespace

        from voice_demo.speaker_segments import CONFIRMATION_SAMPLES, SegmentCall

        call = SegmentCall(SimpleNamespace(frame_samples=160), None, lambda _: 1.0,
                           submit_semantic=self.immediate_semantic)
        call.tracker.revision = 2
        first, second = (asyncio.get_running_loop().create_future() for _ in range(2))
        call.pending.extend(((1, first), (2, second)))
        first.set_result("帮我查天气。")
        self.assertIsNone(call._finals())
        call.tracker.sample += CONFIRMATION_SAMPLES
        call.received_sample += CONTINUATION_SAMPLES
        second.set_result("再看周五降雨。")
        self.assertIsNone(call._finals())
        call.tracker.sample += CONFIRMATION_SAMPLES
        call.received_sample += CONTINUATION_SAMPLES
        self.assertEqual(call._finals(), "帮我查天气。再看周五降雨。")

    async def test_recovered_prefix_still_requires_review_after_cloud_continuation(self):
        import asyncio
        from types import SimpleNamespace

        from voice_demo.speaker_segments import CONFIRMATION_SAMPLES, SegmentCall
        from voice_demo.turn import RecoveredTranscript

        call = SegmentCall(SimpleNamespace(frame_samples=160), None, lambda _: 1.0,
                           submit_semantic=self.immediate_semantic)
        call.tracker.revision = 1

        def complete(revision, text):
            final = asyncio.get_running_loop().create_future()
            final.set_result(text)
            call.pending.append((revision, final))
            self.assertIsNone(call._finals())
            call.tracker.sample += CONFIRMATION_SAMPLES
            call.received_sample += CONTINUATION_SAMPLES
            return call._finals()

        self.assertIsNone(complete(0, RecoveredTranscript("帮我查一下")))
        self.assertEqual(complete(1, "周五的天气。"), RecoveredTranscript("帮我查一下周五的天气。"))
        self.assertEqual(complete(1, "谢谢。"), "谢谢。")

    async def test_confirmed_interruption_recovers_the_single_speaker_buffer_once(self):
        import asyncio

        import numpy as np

        from voice_demo.speaker_segments import SegmentCall

        class Model:
            frame_samples = 160
            scores = [.01, .01]

            def feed(self, _):
                return [self.scores]

        class Recognizer:
            audio = bytearray()
            segments = []

            def feed_nowait(self, pcm):
                self.audio.extend(pcm)

            def finish_segment(self):
                self.segments.append(bytes(self.audio))
                self.audio.clear()
                future = asyncio.get_running_loop().create_future()
                future.set_result("听我说，改到周五。")
                return future

        model, recognizer = Model(), Recognizer()
        call = SegmentCall(model, recognizer, lambda _: 1.0)
        warmup = np.full(160, 3 / 32768, dtype=np.float32)
        speech = np.full(160, 7 / 32768, dtype=np.float32)
        silence = np.zeros(160, np.float32)
        for _ in range(20):
            await call.feed(warmup, listening=False)
        model.scores = [.90, .01]
        for _ in range(35):
            await call.feed(speech, listening=False)
        self.assertFalse(recognizer.audio)
        await call.feed(speech, interrupt_samples=36 * 160)
        self.assertEqual(call.received_sample, 56 * 160)
        model.scores = [.01, .01]
        answers = [await call.feed(silence) for _ in range(50)]
        self.assertEqual([answer for answer in answers if answer], ["听我说，改到周五。"])
        self.assertEqual(recognizer.segments, [b"\x07\x00" * (36 * 160)])

        model.scores = [.90, .90]
        for _ in range(35):
            await call.feed(speech, listening=False)
        self.assertIsNone(await call.feed(speech, interrupt_samples=36 * 160))
        self.assertFalse(recognizer.audio)

    async def test_delayed_playback_scores_stay_muted_and_next_speech_keeps_its_onset(self):
        import asyncio
        from collections import deque
        from types import SimpleNamespace

        import numpy as np

        from voice_demo.speaker_segments import SegmentCall

        for echo in (True, False):
            with self.subTest(echo=echo):
                delayed = deque()
                buffer = bytearray()
                routed = []
                answers = []

                def score(pcm):
                    marker = round(float(pcm[0]) * 32768)
                    delayed.append([.95, .85 if marker in (2, 3) else .01])
                    return [delayed.popleft()] if len(delayed) > 32 else []

                def finish():
                    routed.append(bytes(buffer))
                    buffer.clear()
                    final = asyncio.get_running_loop().create_future()
                    final.set_result("再查一下周五天气。")
                    return final

                async def close():
                    pass

                model = SimpleNamespace(frame_samples=160, feed=score)
                asr = SimpleNamespace(feed_nowait=buffer.extend, finish_segment=finish, close=close)
                call = SegmentCall(model, asr, lambda _: 1, submit_semantic=self.immediate_semantic)

                async def feed(marker, count, *, listening=True):
                    for _ in range(count):
                        answer = await call.feed(np.full(160, marker / 32768, dtype=np.float32),
                                                 listening=listening)
                        if answer is not None:
                            answers.append(answer)

                await feed(1, 60, listening=False)
                await feed(2 if echo else 1, 24, listening=False)
                if not echo:
                    await feed(3, 28)
                await feed(4, 85)
                await call.close()
                if echo:
                    self.assertEqual((routed, answers), ([], []))
                else:
                    self.assertEqual(routed, [b"\x03\x00" * (28 * 160)])
                    self.assertEqual(answers, ["再查一下周五天气。"])

    async def test_playback_spanning_onset_needs_observed_speech_after_reopening(self):
        import asyncio
        from collections import deque
        from types import SimpleNamespace

        import numpy as np

        from voice_demo.speaker_segments import SegmentCall

        for post_mute_frames in (0, 8, 19, 20, 28):
            with self.subTest(post_mute_frames=post_mute_frames):
                delayed = deque()
                buffer = bytearray()
                segments, answers = [], []

                def score(pcm):
                    marker = round(float(pcm[0]) * 32768)
                    delayed.append([.95, .85 if marker in (2, 3) else .01])
                    return [delayed.popleft()] if len(delayed) > 32 else []

                def finish():
                    segments.append(bytes(buffer))
                    buffer.clear()
                    final = asyncio.get_running_loop().create_future()
                    final.set_result("再查一下周五天气。")
                    return final

                async def close():
                    pass

                model = SimpleNamespace(frame_samples=160, feed=score)
                asr = SimpleNamespace(feed_nowait=buffer.extend, finish_segment=finish, close=close)
                call = SegmentCall(model, asr, lambda _: 1, submit_semantic=self.immediate_semantic)

                async def feed(marker, count, *, listening=True):
                    for _ in range(count):
                        pcm = np.full(160, marker / 32768, dtype=np.float32)
                        answer = await call.feed(pcm, listening=listening)
                        if answer is not None:
                            answers.append(answer)

                await feed(1, 60, listening=False)
                await feed(2, 19, listening=False)
                await feed(3, post_mute_frames)
                await feed(4, 85)
                await call.close()
                if post_mute_frames < 20:
                    self.assertEqual((segments, answers), ([], []))
                else:
                    self.assertEqual(segments, [b"\x03\x00" * (post_mute_frames * 160)])
                    self.assertEqual(answers, ["再查一下周五天气。"])

    async def test_short_target_gap_is_preserved_only_when_active_speech_resumes(self):
        import asyncio

        import numpy as np

        from voice_demo.speaker_segments import SegmentCall

        class Model:
            frame_samples = 160

            def feed(self, samples):
                return [self.scores]

        class Recognizer:
            def __init__(self):
                self.audio = bytearray()
                self.segments = []

            def feed_nowait(self, pcm):
                self.audio.extend(pcm)

            def finish_segment(self):
                self.segments.append(bytes(self.audio))
                self.audio.clear()
                return asyncio.get_running_loop().create_future()

        model, asr = Model(), Recognizer()
        call = SegmentCall(model, asr, lambda text: 0.0)

        async def feed(score, value, count, other=.95):
            model.scores = [other, score]
            for _ in range(count):
                await call.feed(np.full(160, value / 32768, dtype=np.float32))

        await feed(.02, 1, 60)
        await feed(.95, 2, 20)
        await feed(.02, 3, 3, other=.05)
        self.assertNotIn(b"\x03\x00", asr.audio)
        await feed(.95, 4, 1)
        await feed(.02, 8, 3)
        await feed(.95, 9, 1)
        await feed(.02, 5, 20)
        await feed(.95, 6, 1)
        await feed(.02, 7, 20)

        blocks = [[pcm[n] for n in range(0, len(pcm), 320)] for pcm in asr.segments]
        self.assertEqual(blocks, [[1] * 8 + [2] * 20 + [3] * 3 + [4, 9], [6]])

    async def test_asr_final_is_independent_of_mixed_audio_quiet(self):
        import asyncio

        import numpy as np

        from voice_demo.speaker_segments import SegmentCall

        class Model:
            frame_samples = 160

            scores_available = True

            def feed(self, pcm):
                return [self.scores] if self.scores_available else []

        class Recognizer:
            def __init__(self):
                self.audio = bytearray()
                self.pending = []

            def feed_nowait(self, pcm):
                self.audio.extend(pcm)

            def finish_segment(self):
                result = asyncio.get_running_loop().create_future()
                self.pending.append((bytes(self.audio), result))
                self.audio.clear()
                return result

        cloud = Recognizer()
        model = Model()
        # The first final on its own also scores complete. The confirmation
        # window must allow the continuation to supersede that decision.
        call = SegmentCall(model, cloud, lambda text: 1.0, submit_semantic=self.immediate_semantic)
        pcm = np.zeros(160, dtype=np.float32)

        async def advance(scores, frames):
            for _ in range(frames):
                model.scores = scores
                value = await call.feed(pcm)
                self.assertIsNone(value)

        await advance([.95, .05], 60)
        await advance([.95, .85], 30)
        await advance([.95, .05], 20)
        self.assertEqual(len(cloud.pending), 1)

        cloud.pending[0][1].set_result("帮我查一下")
        await advance([.95, .05], 18)
        await advance([.95, .85], 30)
        await advance([.95, .05], 20)
        self.assertEqual(len(cloud.pending), 2)
        cloud.pending[1][1].set_result("北京的天气。")
        await advance([.95, .05], 1)
        model.scores_available = False
        await advance([.95, .05], 30)
        model.scores_available = True
        await advance([.95, .05], 11)
        self.assertEqual(await call.feed(pcm), "帮我查一下北京的天气。")
        await advance([.95, .05], 30)

    async def test_explicit_turn_sends_only_selected_interval_and_accepts_incomplete_text(self):
        import asyncio

        import numpy as np

        from voice_demo.speaker_segments import SegmentCall

        class Model:
            frame_samples = 160

            def feed(self, pcm):
                return [[.9, .9]]

        class Recognizer:
            def __init__(self):
                self.audio = bytearray()
                self.segments = []

            def feed_nowait(self, pcm):
                self.audio.extend(pcm)

            def finish_segment(self):
                if not self.audio:
                    return None
                future = asyncio.get_running_loop().create_future()
                self.segments.append((bytes(self.audio), future))
                self.audio.clear()
                return future

            async def close(self):
                self.audio.clear()

        cloud = Recognizer()
        call = SegmentCall(Model(), cloud, lambda text: self.fail("manual confirmation already supplied"))
        outside = np.full(160, .25, np.float32)
        inside = np.full(160, .125, np.float32)
        await call.feed(outside)
        self.assertTrue(await call.begin_manual())
        self.assertFalse(await call.begin_manual())
        for _ in range(5):
            self.assertIsNone(await call.feed(inside))
        final = call.seal_manual()
        self.assertIsNotNone(final)
        self.assertIsNone(call.seal_manual())
        self.assertIsNone(await call.feed(outside))
        self.assertEqual(len(cloud.segments), 1)
        pcm, result = cloud.segments[0]
        self.assertEqual(pcm, (4096).to_bytes(2, "little", signed=True) * 800)
        result.set_result("帮我查一下")
        self.assertEqual(await call.complete_manual(final), "帮我查一下")
        self.assertFalse(call.manual_active)
        self.assertEqual(call.last_boundary, 960)
        self.assertIsNone(await call.feed(outside))
        self.assertTrue(await call.begin_manual())
        self.assertIsNone(call.seal_manual())
        self.assertFalse(call.manual_active)

        from unittest.mock import patch

        self.assertTrue(await call.begin_manual())
        with patch("voice_demo.speaker_segments.MANUAL_LIMIT_SAMPLES", 160):
            await call.feed(inside)
            await call.feed(outside)
        self.assertFalse(call.manual_active)
        self.assertIsNone(call.seal_manual())
        self.assertEqual(len(cloud.segments), 1)
        await call.close()

    async def test_explicit_review_can_seed_only_an_unambiguous_speaker(self):
        import asyncio

        import numpy as np

        from voice_demo.speaker_segments import SegmentCall

        class Model:
            frame_samples = 160
            scores = [.95, .05]

            def feed(self, samples):
                return [self.scores]

            def reset(self):
                pass

        class ASR:
            def __init__(self):
                self.fed = []
                self.segment = None

            def feed_nowait(self, pcm):
                self.fed.append(pcm)

            def finish_segment(self):
                self.segment = asyncio.get_running_loop().create_future()
                return self.segment

            async def close(self):
                pass

        model, asr = Model(), ASR()
        call = SegmentCall(model, asr, lambda _: 1)
        pcm = np.zeros(160, dtype=np.float32)
        self.assertTrue(await call.begin_manual())
        for _ in range(50):
            await call.feed(pcm)
        pending = call.seal_manual()
        pending.set_result("确认的句子")
        self.assertEqual(await call.complete_manual(pending), "确认的句子")
        self.assertIsNone(call.tracker.preferred_slot)
        call.confirm_manual_speaker()
        self.assertEqual(call.tracker.preferred_slot, 0)

        asr.fed.clear()
        model.scores = [.05, .97]
        for _ in range(70):
            await call.feed(pcm)
        self.assertFalse(asr.fed)
        model.scores = [.91, .97]
        for _ in range(30):
            await call.feed(pcm)
        self.assertEqual(call.tracker.target, 0)
        self.assertTrue(asr.fed)
        model.scores = [.05, .97]
        for _ in range(20):
            await call.feed(pcm)
        asr.segment.set_result("下一句")
        submissions = []
        for _ in range(40):
            if text := await call.feed(pcm):
                submissions.append(text)
        self.assertEqual(submissions, ["下一句"])
        self.assertIsNone(call.tracker.preferred_slot)
        await call.reset()

        self.assertTrue(await call.begin_manual())
        model.scores = [.9, .9]
        for _ in range(50):
            await call.feed(pcm)
        pending = call.seal_manual()
        pending.set_result("虽然转写非空")
        await call.complete_manual(pending)
        call.confirm_manual_speaker()
        self.assertIsNone(call.tracker.preferred_slot)
        await call.close()

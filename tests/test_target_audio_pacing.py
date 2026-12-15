import runpy
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from voice_demo import streaming_replay as replay


class TargetAudioPacingTests(unittest.TestCase):
    def test_cli_requires_clock_before_attempting_realtime_target_replay(self):
        script = Path(__file__).resolve().parents[1] / "scripts/replay-streaming-turn.py"
        main = runpy.run_path(str(script))["main"]
        args = [str(script), "--mode", "smart", "--input", "mic.wav", "--target-audio", "target.wav",
                "--realtime", "--version", "demo", "--output", "report.json"]
        stderr = StringIO()
        with patch.object(sys, "argv", args), patch.dict(main.__globals__, git=lambda *_: self.fail("Git reached")):
            with redirect_stderr(stderr), self.assertRaises(SystemExit):
                main()
        self.assertIn("requires --target-audio-availability", stderr.getvalue())

    def test_trace_is_bound_to_inputs_and_original_blocks(self):
        trace = dict(microphone_sha256="mic", target_sha256="target", frames=[
            dict(sample=2560, available_sample=4480),
            dict(sample=5120, available_sample=7040),
            dict(sample=5200, available_sample=7040),
        ])
        options = dict(microphone_sha256="mic", target_sha256="target", sample_count=5200)
        self.assertEqual(replay.validate_target_audio_availability(trace, **options), [4480, 7040, 7040])
        for bad in (
            {**trace, "target_sha256": "different"},
            {**trace, "frames": trace["frames"][:-1]},
            {**trace, "frames": [*trace["frames"][:-1], dict(sample=5200, available_sample=7000)]},
            {**trace, "frames": [dict(sample=2560, available_sample=2559), *trace["frames"][1:]]},
        ):
            with self.assertRaises(ValueError):
                replay.validate_target_audio_availability(bad, **options)

    def test_realtime_release_charges_frontend_without_counting_it_as_decoder_queue(self):
        script = Path(__file__).resolve().parents[1] / "scripts/replay-streaming-turn.py"
        model_frames = runpy.run_path(str(script))["model_frames"]
        states = iter(("speech", "complete", "idle"))
        released = []
        clock = 0.0

        class Decoder:
            def __init__(self, _):
                pass

            def receive(self):
                return {"type": "ready"}

            def predict(self, _):
                nonlocal clock
                clock += .010
                return {"state": next(states)}

            def close(self):
                pass

        def wait(epoch, sample):
            nonlocal clock
            released.append(sample)
            clock = epoch + sample / replay.RATE + .005
            return clock, 5.0

        args = SimpleNamespace(mode="soulx", vad="always-active", realtime=True,
                               target_low_threshold=.35, target_threshold=.65)
        pcm = bytes(2 * 7680)
        with patch.dict(model_frames.__globals__, SoulXProcess=Decoder, wait_for_frame=wait,
                        perf_counter=lambda: clock):
            events, trace, diagnostics = model_frames(args, pcm, pcm, None, [4608, 7168, 9728])
        self.assertEqual(released, [4608, 7168, 9728])
        self.assertEqual(trace[-1]["frontend_delay_ms"], 128.0)
        self.assertEqual(diagnostics["p95_queue_ms"], 5.0)
        self.assertEqual(events[0]["sample"], 7680)
        self.assertAlmostEqual(events[0]["availability_delay_ms"], 143.0)


if __name__ == "__main__":
    unittest.main()

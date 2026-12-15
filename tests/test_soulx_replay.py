from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import runpy
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "docs/test-reports/tools/replay_soulx_local.py"


class SoulXReplayTests(unittest.TestCase):
    def test_qwen_projects_only_last_token_without_shortening_the_cached_input(self):
        config = SimpleNamespace(_attn_implementation="eager")
        qwen = SimpleNamespace(config=config, forward=Mock(return_value="prediction"))
        original = qwen.forward
        optimize = runpy.run_path(str(SCRIPT))["optimize_qwen"]
        optimize(qwen)

        features, cache = object(), object()
        self.assertEqual(qwen.forward(inputs_embeds=features, past_key_values=cache, use_cache=True), "prediction")
        original.assert_called_once_with(
            inputs_embeds=features, past_key_values=cache, use_cache=True, logits_to_keep=1,
        )
        self.assertEqual(config._attn_implementation, "sdpa")

    def test_cli_rejects_selecting_two_qwen_backends(self):
        main = runpy.run_path(str(SCRIPT))["main"]
        args = [str(SCRIPT), "--source", "source", "--bundle", "bundle", "--checkpoint", "weights",
                "--asr", "asr", "--case", "sample.wav", "--output", "report.json", "--device", "mps",
                "--mlx-qwen", "--fast-qwen"]
        stderr = StringIO()
        with patch.object(sys, "argv", args), redirect_stderr(stderr), self.assertRaises(SystemExit):
            main()
        self.assertIn("--mlx-qwen requires --device mps and cannot be combined with --fast-qwen", stderr.getvalue())

    def test_asr_prefetch_starts_before_inference_and_does_not_reuse_for_final_audio(self):
        parallel_asr = runpy.run_path(str(SCRIPT))["ParallelCascade"]
        started = Event()
        consumed = []
        owner = SimpleNamespace(cascade_buffer=np.array([1.]), sampling_rate=16000)

        def recognize(audio, rate):
            consumed.append((tuple(audio), rate))
            started.set()
            return " ".join(str(int(x)) for x in audio)

        with ThreadPoolExecutor(max_workers=1) as pool:
            cascade = parallel_asr(SimpleNamespace(recognize=recognize), pool, np.concatenate)

            def infer(chunk, back, ahead):
                self.assertTrue(started.wait(2))
                owner.cascade_buffer = np.concatenate((owner.cascade_buffer, chunk))
                return cascade.recognize(owner.cascade_buffer, owner.sampling_rate)

            self.assertEqual(cascade.infer(owner, infer, np.array([2.]), None, None), "1 2")
            self.assertEqual(cascade.recognize(np.array([9.]), 16000), "9")
            self.assertEqual(consumed, [((1., 2.), 16000), ((9.,), 16000)])

    def test_asr_prefetch_skips_old_pending_work_when_next_block_needs_a_result(self):
        parallel_asr = runpy.run_path(str(SCRIPT))["ParallelCascade"]
        pending = Future()
        decoder = SimpleNamespace(recognize=Mock(return_value="current"))
        pool = SimpleNamespace(submit=Mock(return_value=pending))
        owner = SimpleNamespace(cascade_buffer=np.array([1.]), sampling_rate=16000)
        cascade = parallel_asr(decoder, pool, np.concatenate)
        cascade.infer(owner, lambda *_: None, np.array([2.]), None, None)

        def infer(chunk, back, ahead):
            owner.cascade_buffer = np.concatenate((owner.cascade_buffer, chunk))
            return cascade.recognize(owner.cascade_buffer, owner.sampling_rate)

        self.assertEqual(cascade.infer(owner, infer, np.array([3.]), None, None), "current")
        pool.submit.assert_called_once()
        np.testing.assert_array_equal(decoder.recognize.call_args.args[0], [1., 3.])


if __name__ == "__main__":
    unittest.main()

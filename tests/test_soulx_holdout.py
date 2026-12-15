from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch


TOOLS = Path(__file__).resolve().parents[1] / "docs/test-reports/tools"


class SoulXHoldoutTests(unittest.TestCase):
    def test_early_positive_and_incomplete_response_do_not_count_as_success(self):
        with patch.object(sys, "path", [str(TOOLS), *sys.path]):
            summarize = runpy.run_path(str(TOOLS / "replay_soulx_holdout.py"))["summarize"]

        def row(label, latency, early=0, background_false=0):
            arm = dict(scoring=dict(fusion_commit=dict(
                p90_ms=latency, early=early, duplicates=0, missed=int(latency is None and not background_false),
                background_false=background_false,
            )), label_bounds=[dict(start_sample=0, end_sample=10000, tail_sample=6000 if label=="complete" else None)],
                       frames=[dict(sample=3200 if early else 6400, fusion="model", state="complete", step_ms=150),
                               dict(sample=10000, fusion=None, state="idle", step_ms=140)])
            return dict(case=dict(label=label, condition="mixed"), arms=dict(pytorch=arm, mlx=arm))

        summary = summarize(dict(cases=[
            row("complete", 350), row("complete", 90, early=1), row("incomplete", None, background_false=1),
        ]))
        for arm in summary.values():
            self.assertEqual(arm["complete"]["unique_on_time"], 1)
            self.assertEqual(arm["complete"]["within_500_ms"], 1)
            self.assertEqual(arm["complete"]["unique_on_time_without_compute"], 1)
            self.assertIsNone(arm["complete"]["p90_ms"])
            self.assertEqual(arm["incomplete"]["negative_with_events"], 1)
            self.assertEqual(arm["incomplete"]["unique_on_time"], 0)


if __name__ == "__main__":
    unittest.main()

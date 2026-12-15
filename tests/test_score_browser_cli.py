import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import wave


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/score-browser-first-pcm.py"


class BrowserScoreToolTests(unittest.TestCase):
    def test_scores_control_events_without_polluting_speech_holdout(self):
        import hashlib

        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            wav = folder / "microphone.wav"
            with wave.open(str(wav), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(bytes(64000))
            labels = folder / "labels.json"
            report = folder / "report.json"
            event_path = folder / "events.jsonl"
            version = "v0.3.0-alpha.29"
            regions = [dict(start_sample=0, tail_sample=4000, end_sample=8000, group="barge_in"),
                       dict(start_sample=8000, tail_sample=None, end_sample=16000, group="background_playback"),
                       dict(start_sample=16000, tail_sample=22500, end_sample=32000, group="voice_hangup")]
            doc = dict(schema="webcall-labels-v1", audio_sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
                       regions=regions)
            labels.write_text(json.dumps(doc))
            events = [dict(type="start", settings=dict(version=version)),
                      dict(type="reply_cancelled", sample=1000, audio_sent=True),
                      dict(type="reply_interrupted", sample=2000, audio_sent=False),
                      dict(type="reply_interrupted", sample=3000, audio_sent=True),
                      dict(type="reply_interrupted", sample=8000, audio_sent=True),
                      dict(type="llm_request", sample=25000, reply_id=2),
                      dict(type="end", sample=32000, reason="hangup")]
            command = [sys.executable, str(SCRIPT), "--call", str(folder), str(labels), "--output", str(report)]

            def score():
                event_path.write_text("\n".join(json.dumps(row) for row in events))
                run = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                return json.loads(report.read_text())

            data = score()
            self.assertEqual(data["summary"]["turns"], 0)
            self.assertEqual(data["submission"]["unmatched"], 0)
            self.assertEqual(data["calls"][0]["end_reason"], "hangup")
            self.assertEqual(data["by_version"][version]["controls"], {
                "barge_in": {"confirmed": 1, "false_trigger": 1},
                "voice_hangup": {"clear": 1, "missing": 1},
            })
            self.assertEqual(data["calls"][0]["controls"][0]["delay_audio_ms"], 187.5)

            events[-1]["reason"] = "voice_hangup"
            data = score()
            self.assertEqual(data["by_version"][version]["controls"]["voice_hangup"], {"clear": 1, "confirmed": 1})
            self.assertEqual(data["calls"][0]["controls"][-1]["delay_audio_ms"], 593.75)

            events[-1]["sample"] = 22000
            self.assertEqual(score()["calls"][0]["controls"][-1]["status"], "early")

            events[-1]["sample"] = 9500
            events[3]["type"] = "reply_cancelled"
            self.assertEqual(score()["by_version"][version]["controls"], {
                "barge_in": {"missing": 1, "false_trigger": 1},
                "voice_hangup": {"false_trigger": 1, "missing": 1},
            })

    def test_latency_thresholds_require_scene_coverage_and_a_known_version(self):
        scorer = runpy.run_path(str(SCRIPT))
        gate = scorer["latency_thresholds"]
        summary = {"turns": 60, "p90_ms": 1500, "alignment_rate": .95}
        counts = dict.fromkeys(scorer["SPEECH_GROUPS"], 15)
        self.assertEqual(gate("v0.3.0-alpha.25", summary, counts), "met")
        self.assertEqual(gate("unknown", summary, counts), "insufficient_data")
        self.assertEqual(gate("v0.3.0-alpha.25", summary, {**counts, "soft": 14}), "insufficient_data")
        self.assertEqual(gate("v0.3.0-alpha.25", {**summary, "alignment_rate": .94}, counts), "unmet")
        self.assertEqual(gate("v0.3.0-alpha.25", {**summary, "p90_ms": None}, counts), "unmet")

    def test_scores_bound_labels_and_background_with_matching_waveform(self):
        import hashlib

        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            wav = folder / "microphone.wav"
            with wave.open(str(wav), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(bytes(64000))
            version = "v0.3.0-alpha.21"
            events = [dict(type="start", settings=dict(version=version)),
                      dict(type="capture_clock", sample=0, context_frame=0, context_rate=48000),
                      dict(type="llm_request", sample=2500, reply_id=1),
                      dict(type="browser_first_pcm", sample=4000, context_frame=12000, context_rate=48000, reply_id=1),
                      dict(type="llm_request", sample=18000, reply_id=2),
                      dict(type="llm_request", sample=19000, reply_id=3, submission_source="manual"),
                      dict(type="capture_clock", sample=32000, context_frame=96000, context_rate=48000)]
            (folder / "events.jsonl").write_text("\n".join(json.dumps(row) for row in events))
            labels = folder / "labels.json"
            report = folder / "report.json"
            regions = [dict(start_sample=0, tail_sample=2400, end_sample=8000, group="overlap"),
                       dict(start_sample=16000, tail_sample=None, end_sample=32000, group="background_locked")]
            doc = dict(schema="webcall-labels-v1", audio_sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
                       regions=regions)
            command = [sys.executable, str(SCRIPT), "--call", str(folder), str(labels), "--output", str(report)]

            labels.write_text(json.dumps(doc))
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            data = json.loads(report.read_text())
            self.assertEqual(data["summary"]["p90_ms"], 100)
            self.assertEqual(data["groups"], {"overlap": 1, "background_locked": 1})
            self.assertEqual(data["submission"]["background_false"], 1)
            self.assertEqual(data["submission"]["unmatched"], 0)
            self.assertEqual(data["calls"][0]["recorded_version"], version)
            self.assertEqual(data["by_version"][version]["groups"], data["groups"])
            self.assertEqual(data["by_version"][version]["latency_thresholds"], "insufficient_data")

            labels.write_text(json.dumps({**doc, "audio_sha256": "a" * 64}))
            wrong = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(wrong.returncode, 0)
            self.assertIn("recording hash", wrong.stderr)

            labels.write_text(json.dumps([{k: v for k, v in row.items() if k != "group"} for row in regions]))
            legacy = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(legacy.returncode, 0, legacy.stderr)

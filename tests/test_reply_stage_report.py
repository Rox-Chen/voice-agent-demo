from pathlib import Path
import runpy
import unittest


class ReplyStageReportTests(unittest.TestCase):
    def test_does_not_count_local_pcm_as_cloud_synthesis_time(self):
        script = Path(__file__).resolve().parents[1] / "scripts/analyze-reply-stages.py"
        analyze = runpy.run_path(str(script))["analyze_call"]
        events = []
        for reply_id, fallback in ((1, True), (2, False), (3, None)):
            began = reply_id * 2000
            for offset, name in ((0, "llm_request"), (150, "llm_done"), (160, "tts_submit"),
                                 (800, "tts_local_start"), (1000, "first_reply_pcm")):
                if name != "first_reply_pcm" or fallback is not None:
                    events.append(dict(type=name, reply_id=reply_id, elapsed_ms=began + offset))
            if fallback:
                events.append(dict(type="tts_fallback", reply_id=reply_id, elapsed_ms=began + 1000))
        local, cloud, missing = analyze(events)["replies"]
        self.assertEqual(local["tts_source"], "local")
        self.assertEqual(local["local_start_to_server_pcm_ms"], 200)
        self.assertIsNone(local["tts_submit_to_server_pcm_ms"])
        self.assertEqual(cloud["tts_source"], "cloud")
        self.assertEqual(cloud["tts_submit_to_server_pcm_ms"], 840)
        self.assertIsNone(cloud["local_start_to_server_pcm_ms"])
        self.assertIsNone(missing["tts_source"])

    def test_retains_missing_replies_and_separates_uplink_from_first_pcm(self):
        script = Path(__file__).resolve().parents[1] / "scripts/analyze-reply-stages.py"
        analyze = runpy.run_path(str(script))["analyze_call"]
        events = [
            dict(type="start", settings=dict(chat_model="qwen-flash", tts_model="fast",
                                             speaker_segments_device="mps", secret="private")),
            dict(type="capture_clock", sample=0, context_rate=48000, context_frame=0, elapsed_ms=100),
            dict(type="llm_request", reply_id=1, elapsed_ms=200, text="private"),
            dict(type="llm_first_text", reply_id=1, elapsed_ms=300),
            dict(type="llm_done", reply_id=1, elapsed_ms=335),
            dict(type="tts_ready", reply_id=1, elapsed_ms=310),
            dict(type="tts_submit", reply_id=1, elapsed_ms=335),
            dict(type="first_reply_pcm", reply_id=1, elapsed_ms=450),
            dict(type="first_render", reply_id=1, elapsed_ms=934, pcm_to_render_ms=15),
            dict(type="browser_first_pcm", reply_id=1, elapsed_ms=950, context_rate=48000, context_frame=28800),
            dict(type="capture_clock", sample=16000, context_rate=48000, context_frame=48000, elapsed_ms=1120),
            dict(type="llm_request", reply_id=2, elapsed_ms=1200),
            dict(type="first_reply_pcm", reply_id=2, elapsed_ms=1350),
        ]
        result = analyze(events)
        first, second = result["replies"]
        self.assertEqual(result["settings"], {"chat_model": "qwen-flash", "tts_model": "fast",
                                              "speaker_segments_device": "mps"})
        self.assertEqual(first["request_to_server_pcm_ms"], 250)
        self.assertEqual(first["request_to_ack_ms"], 750)
        self.assertEqual(first["server_pcm_to_ack_ms"], 500)
        self.assertEqual(first["ack_return_floor_ms"], 218)
        self.assertEqual(first["request_to_browser_pcm_lower_ms"], 250)
        self.assertEqual(first["request_to_browser_pcm_upper_ms"], 532)
        self.assertEqual(first["server_pcm_to_browser_pcm_lower_ms"], 0)
        self.assertEqual(first["server_pcm_to_browser_pcm_upper_ms"], 282)
        self.assertEqual(first["browser_pcm_to_render_ms"], 15)
        self.assertIsNone(second["request_to_ack_ms"])
        self.assertIsNone(second["request_to_browser_pcm_upper_ms"])
        self.assertNotIn("private", str(result))

        events.insert(4, dict(type="gap", elapsed_ms=250))
        self.assertIsNone(analyze(events)["replies"][0]["ack_return_floor_ms"])
        self.assertIsNone(analyze(events)["replies"][0]["request_to_browser_pcm_upper_ms"])

    def test_same_capture_segment_shares_causal_constraints_and_rejects_inconsistent_clocks(self):
        script = Path(__file__).resolve().parents[1] / "scripts/analyze-reply-stages.py"
        analyze = runpy.run_path(str(script))["analyze_call"]
        events = [
            dict(type="capture_clock", sample=0, context_rate=48000, context_frame=0, elapsed_ms=100),
            dict(type="llm_request", reply_id=1, elapsed_ms=200),
            dict(type="first_reply_pcm", reply_id=1, elapsed_ms=450),
            dict(type="llm_request", reply_id=2, elapsed_ms=720),
            dict(type="first_reply_pcm", reply_id=2, elapsed_ms=850),
            dict(type="browser_first_pcm", reply_id=1, elapsed_ms=950, context_rate=48000, context_frame=28800),
            dict(type="capture_clock", sample=16000, context_rate=48000, context_frame=48000, elapsed_ms=1120),
            dict(type="browser_first_pcm", reply_id=2, elapsed_ms=1150, context_rate=48000, context_frame=38400),
        ]
        first, second = analyze(events)["replies"]
        self.assertEqual((first["request_to_browser_pcm_lower_ms"], first["request_to_browser_pcm_upper_ms"]),
                         (418, 532))
        self.assertEqual((second["request_to_browser_pcm_lower_ms"], second["request_to_browser_pcm_upper_ms"]),
                         (130, 212))

        events[4]["elapsed_ms"] = 1000
        for row in analyze(events)["replies"]:
            self.assertIsNone(row["request_to_browser_pcm_lower_ms"])
            self.assertIsNone(row["request_to_browser_pcm_upper_ms"])

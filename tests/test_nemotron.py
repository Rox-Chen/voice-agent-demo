import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from voice_demo.nemotron import NemotronDiarizer
from voice_demo.turn import RATE


class NemotronDeviceTests(unittest.TestCase):
    def test_auto_validates_metal_or_uses_cpu_without_warming_cpu(self):
        for available, failure, wanted, moves in (
            (True, None, "mps", [call("mps")]),
            (False, None, "cpu", [call("cpu")]),
            (True, RuntimeError("Metal is restricted"), "cpu", [call("mps"), call("cpu")]),
            (True, NotImplementedError("Unsupported Metal operation"), "cpu", [call("mps"), call("cpu")]),
        ):
            with self.subTest(available=available, failure=failure):
                modules, model = self.models(available)
                feed = Mock(side_effect=failure)
                with patch.dict("sys.modules", modules), patch.object(NemotronDiarizer, "stream",
                                                                      return_value=SimpleNamespace(feed=feed)):
                    diarizer = NemotronDiarizer("fixture", "auto")
                self.assertEqual(diarizer.device, wanted)
                self.assertEqual(model.to.call_args_list, moves)
                self.assertEqual(feed.call_count, int(available))
                if available:
                    self.assertEqual(len(feed.call_args.args[0]), 8960)

    def test_explicit_metal_surfaces_failure_and_cpu_does_not_probe_metal(self):
        modules, model = self.models(True)
        feed = Mock(side_effect=RuntimeError("Metal is restricted"))
        with patch.dict("sys.modules", modules), patch.object(NemotronDiarizer, "stream",
                                                              return_value=SimpleNamespace(feed=feed)):
            self.assertEqual(NemotronDiarizer("fixture", "cpu").device, "cpu")
            with self.assertRaisesRegex(RuntimeError, "Metal is restricted"):
                NemotronDiarizer("fixture", "mps")
        self.assertEqual(model.to.call_args_list, [call("cpu"), call("mps")])
        modules["torch"].backends.mps.is_available.assert_not_called()
        feed.assert_called_once()

    @staticmethod
    def models(metal_available):
        model = Mock()
        model.eval.return_value = model
        model.to.return_value = model
        processor = Mock()
        processor.feature_extractor = SimpleNamespace(sampling_rate=RATE, hop_length=160)
        processor.num_samples_first_audio_chunk = 5120
        processor.num_samples_per_audio_chunk = 6400
        processor.num_mel_frames_per_step = 24
        processor.audio_chunk_start.return_value = 2560
        torch = SimpleNamespace(set_num_threads=Mock(), backends=SimpleNamespace(
            mps=SimpleNamespace(is_available=Mock(return_value=metal_available))))
        transformers = SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=Mock(return_value=processor)),
                                       AutoModelForAudioFrameClassification=SimpleNamespace(
                                           from_pretrained=Mock(return_value=model)))
        return {"torch": torch, "transformers": transformers}, model

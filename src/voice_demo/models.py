"""Offline streaming ASR, Silero and Smart Turn v3.2."""

import ctypes
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
# The macOS sherpa wheel links this exact ORT install name, but does not
# include it next to its extension. Preload the matching runtime wheel.
if sys.platform == "darwin":
    library = Path(ort.__file__).parent / "capi" / "libonnxruntime.1.24.4.dylib"
    ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)

import sherpa_onnx

from .turn import RATE
from .vendor.whisper_features import compute_whisper_log_mel_features

ASR_NAME = "sherpa-onnx-streaming-zipformer-small-ctc-zh-int8-2025-04-01"


def _session(path: Path):
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


class Silero:
    def __init__(self, session):
        self.session = session
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(64, dtype=np.float32)

    def score(self, block):
        samples = np.concatenate((self.context, block))
        probability, self.state = self.session.run(
            None,
            {"input": samples[None, :], "state": self.state, "sr": np.array(RATE, dtype=np.int64)},
        )
        self.context = samples[-64:]
        return float(probability.item())


class AsrStream:
    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.stream = recognizer.create_stream()

    def feed(self, samples):
        self.stream.accept_waveform(RATE, samples)
        return self._result()

    def finish(self):
        # Flush the CTC encoder's remaining chunks even on the fast audio endpoint.
        self.stream.accept_waveform(RATE, np.zeros(3 * RATE // 4, dtype=np.float32))
        self.stream.input_finished()
        return self._result()

    def _result(self):
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        return self.recognizer.get_result(self.stream).strip()


class Models:
    def __init__(self, root: Path):
        silero = root / "silero-vad.onnx"
        smart_turn = root / "smart-turn-v3.2-cpu.onnx"
        folder = root / ASR_NAME
        for path in (silero, smart_turn, folder / "model.int8.onnx", folder / "tokens.txt"):
            if not path.is_file():
                raise FileNotFoundError(path)
        self.silero = _session(silero)
        self.smart_turn = _session(smart_turn)
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
            tokens=str(folder / "tokens.txt"),
            model=str(folder / "model.int8.onnx"),
            num_threads=2,
            sample_rate=RATE,
            feature_dim=80,
            enable_endpoint_detection=False,
            decoding_method="greedy_search",
        )

    def vad(self):
        return Silero(self.silero)

    def asr(self):
        return AsrStream(self.recognizer)

    def smart_score(self, audio):
        audio = audio[-8 * RATE:]
        padded = np.pad(audio, (8 * RATE - audio.size, 0))
        features = compute_whisper_log_mel_features(padded)[None, :, :]
        return float(self.smart_turn.run(None, {"input_features": features})[0].item())

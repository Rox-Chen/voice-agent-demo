"""Local FireRed personalized VAD with an ephemeral, per-call ECAPA enrollment."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .models import _session
from .turn import BLOCK, QUIET, RATE, DurationGate

HOP = 160
ENROLLMENT_SAMPLES = 2 * RATE
ENROLLMENT_END_SAMPLES = RATE * 320 // 1000
ENROLLMENT_TIMEOUT_SAMPLES = 12 * RATE
ECAPA_FILES = ("hyperparams.yaml", "embedding_model.ckpt", "classifier.ckpt",
               "mean_var_norm_emb.ckpt", "label_encoder.txt")


class PersonalVADModel:
    @staticmethod
    def installed(root):
        return (root / "pvad.onnx").is_file() and all((root / "ecapa" / name).is_file() for name in ECAPA_FILES)

    def __init__(self, root: Path):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        torch.set_num_threads(1)
        self.torch = torch
        self.network = _session(root / "pvad.onnx")
        speaker_model = str((root / "ecapa").resolve())
        with TemporaryDirectory(prefix="webcall-ecapa-") as cache:
            self.encoder = EncoderClassifier.from_hparams(
                source=speaker_model, savedir=cache, overrides={"pretrained_path": speaker_model},
                run_opts={"device": "cpu"})

    def embedding(self, audio):
        torch = self.torch
        with torch.inference_mode():
            vector = self.encoder.encode_batch(torch.from_numpy(audio)[None])[0, 0]
            return torch.nn.functional.normalize(vector, dim=0)[None].cpu().numpy()

    def score(self, frame, speaker, mel, gru):
        _, probability, mel, gru = self.network.run(None, {
            "input_audio": frame[None, :], "spkemb": speaker, "mel_buffer": mel, "gru_buffer": gru,
        })
        return float(probability.item()), mel, gru


class PersonalVADSession:
    def __init__(self, model, vad, *, min_rms, threshold, hold_ms):
        self.model = model
        self.vad = vad
        self.gate = DurationGate(min_rms)
        self.threshold = threshold
        self.hold_samples = hold_ms * RATE // 1000
        self.speaker = None
        self.reset()

    @property
    def ready(self):
        return self.speaker is not None

    def reset(self):
        self.vad.reset()
        self.chunks = []
        self.elapsed = 0
        self.enrollment_silence = 0
        self.pending = np.empty(0, dtype=np.float32)
        self.mel = np.zeros((1, 80, 15), dtype=np.float32)
        self.gru = np.zeros((2, 1, 256), dtype=np.float32)
        self.hold_remaining = 0

    def enroll(self, block):
        self.elapsed += BLOCK
        level = float(np.sqrt(np.mean(block * block)))
        if self.gate.accepts(self.vad.score(block), level):
            self.enrollment_silence = 0
            if len(self.chunks) * BLOCK < ENROLLMENT_SAMPLES:
                self.chunks.append(block)
        else:
            self.enrollment_silence += BLOCK
        if len(self.chunks) * BLOCK >= ENROLLMENT_SAMPLES and self.enrollment_silence >= ENROLLMENT_END_SAMPLES:
            self.speaker = self.model.embedding(np.concatenate(self.chunks))
            self.reset()
            return "ready"
        if self.elapsed >= ENROLLMENT_TIMEOUT_SAMPLES:
            return "timeout"
        return None

    def filter(self, block):
        pending = np.concatenate((self.pending, block))
        end = len(pending) // HOP * HOP
        keep = False
        for offset in range(0, end, HOP):
            score, self.mel, self.gru = self.model.score(
                pending[offset:offset + HOP], self.speaker, self.mel, self.gru)
            target = score >= self.threshold
            if target:
                self.hold_remaining = self.hold_samples
            keep |= target or self.hold_remaining > 0
            self.hold_remaining = max(0, self.hold_remaining - HOP)
        self.pending = pending[end:]
        return block if keep else QUIET

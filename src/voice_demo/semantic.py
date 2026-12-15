"""Track the latest classification without queueing obsolete ASR revisions."""

import logging

import numpy as np

LOG = logging.getLogger(__name__)


class FireRedTurnDetector:
    def __init__(self, root):
        from onnxruntime import InferenceSession, SessionOptions
        from tokenizers import Tokenizer

        for path in (root / "chinese_best_model_q8.onnx", root / "tokenizer.json"):
            if not path.is_file():
                raise FileNotFoundError(path)
        options = SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self._session = InferenceSession(str(root / "chinese_best_model_q8.onnx"),
                                         sess_options=options, providers=["CPUExecutionProvider"])
        self._tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=128, direction="left")
        self._tokenizer.enable_padding(length=128, pad_id=self._tokenizer.token_to_id("[PAD]"))

    def __call__(self, text):
        tokens = self._tokenizer.encode(text, add_special_tokens=False)
        results = self._session.run(None, {
            "input_ids": np.array([tokens.ids], dtype=np.int64),
            "attention_mask": np.array([tokens.attention_mask], dtype=np.int64),
        })
        logits = np.asarray(results[0]).reshape(-1)
        weights = np.exp(logits - logits.max())
        return float(weights[-1] / weights.sum())


class SemanticTracker:
    def __init__(self, scorer, *, submit=None):
        self._scorer = scorer
        self._submit = submit
        self._pending = None
        self._revision = 0
        self.reset()

    def reset(self):
        self._revision += 1
        self._attempted = self._revision
        self._text = ""
        self._sample = 0
        self._score = None
        if self._pending is not None and self._pending[1].cancel():
            self._pending = None

    def observe(self, text, sample):
        if text != self._text:
            self._revision += 1
            self._text = text
            self._sample = sample
            self._score = None
        self._advance()

    def usable_score(self, speech_end, tolerance_samples, *, after=0):
        self._advance()
        if self._sample >= max(speech_end - tolerance_samples, after):
            return self._score
        return None

    def _advance(self):
        if self._pending is not None:
            revision, future = self._pending
            if not future.done():
                return
            self._pending = None
            if revision == self._revision:
                try:
                    self._score = future.result()
                except Exception:
                    LOG.exception("Semantic turn prediction failed")
        if not self._text or self._attempted == self._revision:
            return
        self._attempted = self._revision
        if self._submit is None:
            self._score = self._scorer(self._text)
        else:
            self._pending = (self._revision, self._submit(self._scorer, self._text))

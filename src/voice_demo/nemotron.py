"""Optional, local causal Nemotron speaker-score stream."""

import logging

import numpy as np

from .turn import RATE

LOG = logging.getLogger(__name__)


class NemotronDiarizer:
    def __init__(self, folder, device="cpu"):
        import torch
        import transformers

        torch.set_num_threads(2)
        self.torch = torch
        self.device = device
        if device == "auto":
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = transformers.AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.processor.set_streaming_mode("ultra_low_latency")
        if self.processor.feature_extractor.sampling_rate != RATE:
            raise ValueError("Expected a 16 kHz diarization model")
        self.model = transformers.AutoModelForAudioFrameClassification.from_pretrained(
            folder, local_files_only=True).eval()
        self.frame_samples = self.processor.feature_extractor.hop_length
        try:
            self.model = self.model.to(self.device)
            if self.device == "mps":
                processor = self.processor
                cached_chunk_end = (processor.audio_chunk_start(processor.num_mel_frames_per_step)
                                    + processor.num_samples_per_audio_chunk)
                warmup = max(processor.num_samples_first_audio_chunk, cached_chunk_end)
                self.stream().feed(np.zeros(warmup, np.float32))
        except RuntimeError as error:
            if device != "auto" or self.device != "mps":
                raise
            LOG.warning("Nemotron Metal 初始化失败（%s），使用 CPU。", type(error).__name__)
            self.model = self.model.to("cpu")
            self.device = "cpu"

    def stream(self):
        return NemotronStream(self)


class NemotronStream:
    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.frame_samples = recognizer.frame_samples
        self.reset()

    def reset(self):
        self.buffer = np.zeros(0, np.float32)
        self.offset = self.next_frame = 0
        self.cache = None

    def feed(self, samples):
        r = self.recognizer
        processor = r.processor
        self.buffer = np.concatenate((self.buffer, samples))
        scores = []
        with r.torch.inference_mode():
            while True:
                first = self.next_frame == 0
                start = 0 if first else processor.audio_chunk_start(self.next_frame)
                size = (processor.num_samples_first_audio_chunk if first else
                        processor.num_samples_per_audio_chunk)
                relative = start - self.offset
                if relative + size > len(self.buffer):
                    break
                window = self.buffer[relative:relative + size]
                inputs = processor(window, sampling_rate=RATE, return_tensors="pt",
                                   is_streaming=True, is_first_audio_chunk=first).to(r.device)
                output = r.model(**inputs, speaker_cache=self.cache)
                self.cache = output.speaker_cache
                rows = output.logits[0].sigmoid().cpu().tolist()
                if len(rows) != processor.num_mel_frames_per_step:
                    raise ValueError("Unexpected speaker score timeline")
                scores.extend(rows)
                self.next_frame += len(rows)
                keep = processor.audio_chunk_start(self.next_frame)
                self.buffer = self.buffer[keep - self.offset:]
                self.offset = keep
        return scores

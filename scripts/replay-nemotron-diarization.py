"""Replay the official Nemotron 3 speaker model at its original input clock."""

import argparse
import hashlib
import json
from math import ceil
from pathlib import Path
import sys
from time import perf_counter
import wave

import numpy as np

from voice_demo.diarization_replay import diarizer_chunk_bounds
from voice_demo.pvad_replay import ReferenceSpan, reference_audio
from voice_demo.streaming_replay import RATE, nearest_rank, wait_for_frame


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_audio(path):
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getsampwidth(), source.getnchannels()) != (RATE, 2, 1):
            raise ValueError("Expected 16 kHz mono PCM16 WAV")
        return np.frombuffer(source.readframes(source.getnframes()), "<i2").astype(np.float32) / 32768


def deny_network(event, _):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError("Diarization replay requires local model files")


def replay(audio, prefix, processor, model, *, realtime, device):
    import torch

    combined = np.concatenate((prefix, audio))
    hop = processor.feature_extractor.hop_length
    step = processor.num_mel_frames_per_step
    prefix_frames = len(prefix) // hop
    enrollment = np.zeros(model.config.head_config.num_speakers, dtype=np.int64)
    frames, processing, queues = [], [], []
    cache = epoch = None
    with torch.inference_mode():
        for frame, start, end in diarizer_chunk_bounds(len(combined), processor):
            received = end - len(prefix)
            if realtime and received > 0:
                if epoch is None:
                    epoch = perf_counter()
                began, queued = wait_for_frame(epoch, received)
            else:
                began, queued = perf_counter(), 0.0
            inputs = processor(combined[start:end], sampling_rate=RATE, return_tensors="pt",
                               is_streaming=True, is_first_audio_chunk=frame == 0).to(device)
            output = model(**inputs, speaker_cache=cache)
            cache = output.speaker_cache
            probabilities = output.logits[0].sigmoid().cpu().numpy()
            finished = perf_counter()
            if len(probabilities) != step:
                raise ValueError("Unexpected model output timeline")
            if received <= 0:
                enrollment += (probabilities >= .60).sum(axis=0)
            index = frame - prefix_frames
            if index < 0:
                continue
            available = max(received, ceil((finished - epoch) * RATE)) if realtime else received
            processing.append((finished - began) * 1000)
            queues.append(queued)
            frames.extend(dict(index=index + offset, received_sample=received, available_sample=available,
                               speaker_scores=scores) for offset, scores in enumerate(probabilities.tolist()))

    if enrollment.max() < 30 or np.count_nonzero(enrollment == enrollment.max()) != 1:
        raise ValueError("Could not identify one active speaker during the reference")
    return dict(samples=len(audio), enrolled_speaker=int(enrollment.argmax()),
                enrollment_frames_over_threshold=enrollment.tolist(), prefix_samples=len(prefix),
                diarizer_frame_seconds=hop / RATE, realtime=realtime, frames=frames,
                input_buffer_ms=processor.streaming_latency_ms, block_period_ms=step * hop * 1000 / RATE,
                step_p95_ms=nearest_rank(processing, .95), queue_p95_ms=nearest_rank(queues, .95),
                max_queue_ms=max(queues, default=0.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--reference-audio", required=True, type=Path)
    parser.add_argument("--reference-spans", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    if len({path.stem for path in args.audio}) != len(args.audio):
        parser.error("Input WAV names must be distinct")
    sys.addaudithook(deny_network)
    import torch
    import transformers

    torch.set_num_threads(2)
    processor = transformers.AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.set_streaming_mode("ultra_low_latency")
    model = transformers.AutoModelForAudioFrameClassification.from_pretrained(
        args.model, local_files_only=True
    ).eval().to(args.device)
    if processor.feature_extractor.sampling_rate != RATE:
        parser.error("Expected the official 16 kHz microphone model")
    spans = [ReferenceSpan(**row) for row in json.loads(args.reference_spans.read_text())]
    reference = reference_audio(read_audio(args.reference_audio), spans)
    stride = processor.num_mel_frames_per_step * processor.feature_extractor.hop_length
    prefix = np.pad(reference, (0, -len(reference) % stride))
    evidence = dict(reference_sha256=digest(args.reference_audio),
                    reference_spans_sha256=digest(args.reference_spans),
                    model_sha256=digest(args.model / "model.safetensors"),
                    torch=torch.__version__, transformers=transformers.__version__, device=args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.audio:
        trial = replay(read_audio(path), prefix, processor, model, realtime=args.realtime, device=args.device)
        report = dict(trial, audio_sha256=digest(path), **evidence)
        (args.output / f"{path.stem}.nemotron.json").write_text(json.dumps(report, indent=2) + "\n")
        print(path.stem, len(trial["frames"]), trial["enrolled_speaker"], trial["step_p95_ms"], flush=True)


if __name__ == "__main__":
    main()

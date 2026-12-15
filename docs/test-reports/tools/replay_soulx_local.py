"""Measure the SoulX state machine with local Mandarin Zipformer in offline replay."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import asdict
from functools import partial
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from time import perf_counter
import sys
import wave

from voice_demo.soulx_checkpoint import load_bundle
from voice_demo.streaming_replay import (
    BLOCK, RATE, Label, TurnFusion, chunks, nearest_rank, score_events,
    validate_target_audio_availability, wait_for_frame,
)


STATES = {
    "<|user_idle|>": "idle",
    "<|user_nonidle|>": "speech",
    "<|user_complete|>": "complete",
    "<|user_incomplete|>": "incomplete",
    "<|user_backchannel|>": "backchannel",
}


def block_network(event, _args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError("The local replay cannot access the network")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class InferOptions(SimpleNamespace):
    def __getitem__(self, name):
        return getattr(self, name)


class ReplayTokenizer:
    """Keep the vocabulary addressable by Qwen; audio uses a separate codebook."""

    def __init__(self, path, vocab_size):
        from tokenizers import Tokenizer

        config = json.loads(path.read_text())
        kept = []
        for token in config["added_tokens"]:
            index = token["id"]
            if index < vocab_size:
                kept.append(token)
            elif token["content"] != f"<|audio_{index - 151700}|>":
                raise ValueError(f"Unexpected token outside the Qwen vocabulary: {index}")
        config["added_tokens"] = kept
        self.backend = Tokenizer.from_str(json.dumps(config, ensure_ascii=False))
        if self.backend.get_vocab_size() != vocab_size:
            raise ValueError("Tokenizer and Qwen vocabulary sizes differ")

    def encode(self, text, add_special_tokens=True):
        return self.backend.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, token_id):
        return self.backend.decode([int(token_id)], skip_special_tokens=False)


def optimize_qwen(llm):
    llm.config._attn_implementation = "sdpa"
    # SoulX uses the last row of logits, while all input positions update the cache.
    llm.forward = partial(llm.forward, logits_to_keep=1)


def make_mlx_qwen(llm, np, torch):
    """Load the same hydrated Qwen weights into the local MLX implementation."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.models.qwen3 import Model, ModelArgs

    tensors = llm.state_dict()
    head, embedding = tensors["lm_head.weight"], tensors["model.embed_tokens.weight"]
    tied = head.data_ptr() == embedding.data_ptr() or torch.equal(head, embedding)
    config = {**llm.config.to_dict(), "tie_word_embeddings": tied}
    model = Model(ModelArgs.from_dict(config))
    weights = [(key, mx.array(value.cpu().numpy())) for key, value in tensors.items()
               if key != "lm_head.weight" or not tied]
    model.load_weights(weights, strict=True)
    mx.eval(model.parameters())

    def forward(*, inputs_embeds, past_key_values, use_cache):
        if not use_cache:
            raise ValueError("MLX Qwen replay requires the streaming cache")
        cache = make_prompt_cache(model) if past_key_values is None else past_key_values
        embeds = mx.array(inputs_embeds.cpu().numpy())
        hidden = model.model(None, cache, input_embeddings=embeds)[:, -1:, :]
        logits = model.model.embed_tokens.as_linear(hidden) if tied else model.lm_head(hidden)
        mx.eval(logits)
        return SimpleNamespace(
            logits=torch.from_numpy(np.array(logits)).to(inputs_embeds.device),
            past_key_values=cache,
        )

    return forward


class ParallelCascade:
    """Decode at most one speculative window while SoulX consumes the same PCM."""

    def __init__(self, decoder, pool, concatenate):
        self.decoder = decoder
        self.pool = pool
        self.concatenate = concatenate
        self.lock = Lock()
        self.pending = None
        self.owner = None

    def infer(self, owner, step, chunk, back, ahead):
        if self.pending is None or self.pending.done():
            samples = self.concatenate((owner.cascade_buffer, chunk))
            self.pending = self.pool.submit(self.decode, samples, owner.sampling_rate)
            self.owner = owner
        try:
            return step(chunk, back, ahead)
        finally:
            self.owner = None

    def recognize(self, audio, rate):
        if self.owner is not None and audio is self.owner.cascade_buffer and rate == self.owner.sampling_rate:
            return self.pending.result()
        return self.decode(audio, rate)

    def decode(self, audio, rate):
        with self.lock:
            return self.decoder.recognize(audio, rate)

    def settle(self):
        if self.pending is not None:
            wait((self.pending,))
            self.pending = None


def build_replay(source, bundle, checkpoint, asr_dir, threads, device, *, fast_qwen=False, mlx_qwen=False, asr_pool=None):
    sys.addaudithook(block_network)
    sys.path.insert(0, str(source.resolve()))
    import numpy as np
    import torch
    from config.config import RunConfig
    from service.model import TurnModel
    from transformers import WhisperFeatureExtractor
    from voice_demo.models import AsrStream
    import sherpa_onnx

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch cannot access Metal in this execution environment")
    dtype = torch.float16 if device == "mps" else torch.float32
    options = RunConfig()
    options.infer_config = InferOptions(**asdict(options.infer_config))
    options.infer_config.device = device
    options.infer_config.max_wait_num = 8
    options.infer_config.max_mistake_num = 3
    options.infer_config.input = SimpleNamespace(**options.infer_config.input)

    recognizer = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
        tokens=str(asr_dir / "tokens.txt"),
        model=str(asr_dir / "model.int8.onnx"),
        num_threads=2,
        sample_rate=RATE,
        feature_dim=80,
        enable_endpoint_detection=False,
        decoding_method="greedy_search",
    )

    class LocalASR:
        def recognize(self, audio, rate):
            if rate != RATE:
                raise ValueError("Expected 16 kHz PCM")
            stream = AsrStream(recognizer)
            stream.feed(np.asarray(audio, dtype=np.float32))
            return stream.finish()

    class Replay(TurnModel):
        def _init_load_model(self, _config_path):
            encoder, projector, llm = load_bundle(bundle, checkpoint, device=device, dtype=dtype)
            if fast_qwen:
                optimize_qwen(llm)
            extractor = WhisperFeatureExtractor.from_pretrained(bundle / "glm-4-voice-tokenizer", local_files_only=True)

            def extract(*audio, **kwargs):
                # Run the FFT on CPU and preserve the integer attention mask.
                features = extractor(*audio, **{**kwargs, "device": "cpu"})
                features["input_features"] = features["input_features"].to(dtype=dtype)
                return features

            extract.hop_length = extractor.hop_length
            self.model = SimpleNamespace(
                glm_tokenizer=encoder,
                audio_projector=projector,
                llm=make_mlx_qwen(llm, np, torch) if mlx_qwen else llm,
                tokenizer=ReplayTokenizer(bundle / "Qwen3-0.6B-expand_vocab_v2/tokenizer.json", llm.config.vocab_size),
                feature_extractor=extractor if device == "cpu" else extract,
                token_samples=1280,
                asr_eos_token_id=options.model_config.asr_eos_token_id,
            )
            self.embed_tokens_func = llm.get_input_embeddings()
            self.cascade_asr = LocalASR()
            if asr_pool is not None:
                self.cascade_asr = ParallelCascade(self.cascade_asr, asr_pool, np.concatenate)
            self.config = options

        def infer(self, *args):
            step = super().infer
            output = self.cascade_asr.infer(self, step, *args) if asr_pool is not None else step(*args)
            self.raw_state = output[0]
            return output

    with torch.inference_mode():
        return Replay(), np, torch


def run_case(model, np, torch, path, realtime):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected 16 kHz mono PCM16")
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
    stem = path.stem.removesuffix(".mic").removesuffix(".target")
    labels_file = path.with_name(f"{stem}.labels.json")
    labels = [Label(**row) for row in json.loads(labels_file.read_text())]
    audio_sha = digest(path)
    releases = None
    if path.name.endswith(".target.wav"):
        trace = json.loads(path.with_name(f"{stem}.availability.json").read_text())
        releases = validate_target_audio_availability(
            trace, microphone_sha256=digest(path.with_name(f"{stem}.mic.wav")),
            target_sha256=audio_sha, sample_count=len(pcm),
        )
    rows = []
    fusion = TurnFusion()
    np.random.seed(model.config.infer_config.seed)
    model.reset()
    epoch = perf_counter()
    with torch.inference_mode():
        for index, (sample, frame) in enumerate(chunks(pcm)):
            available = sample if releases is None else releases[index]
            start, queue_ms = wait_for_frame(epoch, available) if realtime else (perf_counter(), 0.)
            model.raw_state = None
            result = model.process(frame)
            elapsed = (perf_counter() - start) * 1000
            state = STATES[model.raw_state] if model.raw_state is not None else "blank"
            rows.append(dict(sample=sample, available_sample=available, state=state, demo_state=result["state"],
                             fusion=fusion.feed(state, sample), step_ms=round(elapsed, 3), queue_ms=round(queue_ms, 3)))
    steps = [row for row in rows if row["state"] != "blank"]
    completed = [row for row in rows if row["state"] == "complete"]
    speaks = [row for row in rows if row["demo_state"] == "speak"]
    fused = [row for row in rows if row["fusion"]]
    scoring = {}
    for name, events in (("model_complete", completed), ("demo_speak", speaks), ("fusion_commit", fused)):
        availability = {row["sample"]: (row["available_sample"] - row["sample"]) * 1000 / RATE
                        + row["queue_ms"] + row["step_ms"] for row in events} if realtime else None
        scoring[name] = score_events([row["sample"] for row in events], labels, num_samples=len(pcm),
                                     availability_ms=availability)
    return dict(audio_sha256=audio_sha, labels_sha256=digest(labels_file),
                label_bounds=[asdict(label) for label in labels],
                state_counts=dict(Counter(row["state"] for row in rows)), scoring=scoring, frames=rows,
                p95_step_ms=nearest_rank([row["step_ms"] for row in steps], .95),
                p95_queue_ms=nearest_rank([row["queue_ms"] for row in steps], .95),
                final_queue_ms=rows[-1]["queue_ms"] if rows else None,
                cadence_ms=BLOCK * 1000 / RATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--case", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--fast-qwen", action="store_true", help="Use SDPA and project only the last token")
    parser.add_argument("--mlx-qwen", action="store_true", help="Compare the experimental FP16 MLX backend")
    parser.add_argument("--parallel-asr", action="store_true", help="Speculatively decode the current cascade window")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.mlx_qwen and (args.device != "mps" or args.fast_qwen):
        parser.error("--mlx-qwen requires --device mps and cannot be combined with --fast-qwen")
    result = dict(
        source_files={name: digest(args.source / name) for name in ("service/model.py", "utils/MyTn/textnorm.py")},
        checkpoint_sha256=digest(args.checkpoint),
        asr_files={name: digest(args.asr / name) for name in ("model.int8.onnx", "tokens.txt")},
        threads=args.threads, realtime=args.realtime, device=args.device,
        fast_qwen=args.fast_qwen, mlx_qwen=args.mlx_qwen, parallel_asr=args.parallel_asr,
        cases={},
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        model, np, torch = build_replay(
            args.source, args.bundle, args.checkpoint, args.asr, args.threads, args.device,
            fast_qwen=args.fast_qwen, mlx_qwen=args.mlx_qwen, asr_pool=pool if args.parallel_asr else None,
        )
        result["torch"] = torch.__version__
        if args.mlx_qwen:
            result["mlx_versions"] = {package: version(package) for package in ("mlx", "mlx-metal", "mlx-lm")}
        for path in args.case:
            result["cases"][path.name] = run_case(model, np, torch, path, args.realtime)
            if args.parallel_asr:
                model.cascade_asr.settle()
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(f"Finished {path.name}", flush=True)


if __name__ == "__main__":
    main()

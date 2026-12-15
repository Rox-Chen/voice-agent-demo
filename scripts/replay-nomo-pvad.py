"""Run the public nomo-pvad wrapper on local audio and export a WebCall evidence trace."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import wave

import numpy as np

from voice_demo.pvad_replay import ReferenceSpan, reference_audio
from voice_demo.streaming_replay import BLOCK, RATE, chunks, nearest_rank, validate_target_trace


def block_network(event, _args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError("Private audio replay uses local weights and disabled network")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load(path):
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected 16 kHz mono PCM16 WAV")
        return np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32) / 32768


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--eres", type=Path, required=True)
    parser.add_argument("--reference-audio", type=Path, required=True)
    parser.add_argument("--reference-spans", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("audio", nargs="+", type=Path)
    args = parser.parse_args()
    if len({path.stem for path in args.audio}) != len(args.audio):
        parser.error("Input WAV stems must be distinct")
    revision = subprocess.check_output(["git", "-C", args.source, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", args.source, "status", "--porcelain", "--untracked-files=no"], text=True):
        parser.error("Use a clean upstream checkout")
    checkpoint = args.source / "weights" / "nomo_pvad.pt"
    encoder = args.eres / "pretrained_eres2netv2.ckpt"
    hashes = {path.name: digest(path) for path in (checkpoint, encoder)}
    if hashes[checkpoint.name] != "0acf2f3e75409b172771663fd1bee31af2760dba4e25b1353d2c26726b6412d1":
        parser.error("Checkpoint does not match the published SHA-256")
    sys.addaudithook(block_network)
    sys.path.insert(0, str(args.source.resolve()))
    import torch
    from nomo_pvad import NomoPVAD, NomoPVADSession

    torch.set_num_threads(args.threads)
    model = NomoPVAD(str(checkpoint), str(args.eres))
    spans = [ReferenceSpan(**row) for row in json.loads(args.reference_spans.read_text())]
    reference = load(args.reference_audio)
    started = perf_counter()
    embedding = model.extract_emb(reference_audio(reference, spans))
    enrollment_ms = (perf_counter() - started) * 1000
    reference_sha = digest(args.reference_audio)
    spans_sha = digest(args.reference_spans)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.audio:
        audio = load(path)
        audio_sha = digest(path)
        same_recording = audio.shape == reference.shape and np.array_equal(audio, reference)
        ready = spans[-1].end_sample if same_recording else 0
        session = NomoPVADSession(model)
        session.set_enrollment_emb(embedding.cpu().numpy())
        measured = []
        frames = []
        for end, block in chunks(audio):
            score = None
            if len(block) == BLOCK and end - len(block) >= ready:
                started = perf_counter()
                score = session.process_chunk(block)
                measured.append((perf_counter() - started) * 1000)
            frames.append(dict(end_sample=end, score=score, tail_sample=None))
        trace = dict(model="nomo-pvad", upstream_commit=revision, model_sha256=hashes, audio_sha256=audio_sha,
                     reference_ready_sample=ready, reference_sha256=reference_sha,
                     reference_spans_sha256=spans_sha, reference_seconds=sum(s.end_sample-s.start_sample for s in spans)/RATE,
                     enrollment_ms=enrollment_ms, p95_block_ms=nearest_rank(measured, .95), frames=frames)
        validate_target_trace(trace, audio_sha256=audio_sha, sample_count=len(audio))
        (args.output / f"{path.stem}.pvad.json").write_text(json.dumps(trace, indent=2) + "\n")
        print(path.stem, len(measured), round(trace["p95_block_ms"] or 0, 3), flush=True)


if __name__ == "__main__":
    main()

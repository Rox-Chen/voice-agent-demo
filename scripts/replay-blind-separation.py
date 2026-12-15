"""Run an offline Conv-TasNet and ECAPA comparison on the original microphone clock."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import sys
from time import perf_counter
import wave

import numpy as np

from voice_demo.pvad import ECAPA_FILES, PersonalVADModel
from voice_demo.pvad_replay import ReferenceSpan, reference_audio
from voice_demo.separation_replay import assemble_target, calibrate_tracks, select_track
from voice_demo.streaming_replay import RATE, nearest_rank


def block_network(event, _args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError("Blind separation replay requires locally provisioned weights")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_audio(path):
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getsampwidth(), source.getnchannels()) != (RATE, 2, 1):
            raise ValueError("Expected 16 kHz mono PCM16 WAV")
        return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768


def write_audio(path, audio):
    with wave.open(str(path), "wb") as target:
        target.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        target.writeframes(np.rint(np.clip(audio * 32768, -32768, 32767)).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--speaker-model", required=True, type=Path)
    parser.add_argument("--reference-audio", required=True, type=Path)
    parser.add_argument("--reference-spans", required=True, type=Path)
    parser.add_argument("--sample-rate", type=int, choices=(8000, RATE), required=True)
    parser.add_argument("--minimum", type=float, default=.35)
    parser.add_argument("--margin", type=float, default=.08)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not -1 <= args.minimum <= 1 or not 0 < args.margin <= 2:
        parser.error("Use a valid cosine similarity minimum and positive margin")
    if len({p.stem for p in args.audio}) != len(args.audio):
        parser.error("Use distinct input WAV stems")

    sys.addaudithook(block_network)
    import torch
    import torchaudio.functional as audio_ops
    from asteroid.models import ConvTasNet

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["model_name"] != "ConvTasNet" or checkpoint["model_args"]["fb_name"] != "FreeFB":
        parser.error("Expected a ConvTasNet checkpoint using the FreeFB filterbank")
    model = ConvTasNet.from_pretrained(checkpoint).eval()
    speaker = PersonalVADModel(args.speaker_model)
    spans = [ReferenceSpan(**row) for row in json.loads(args.reference_spans.read_text())]
    reference_pcm = read_audio(args.reference_audio)
    reference = speaker.embedding(reference_audio(reference_pcm, spans)).reshape(-1)
    reference_hash = digest(args.reference_audio)
    model_hashes = {name: digest(args.speaker_model / "ecapa" / name) for name in ECAPA_FILES}
    model_hashes["separator"] = digest(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    window = 4 * RATE
    for path in args.audio:
        raw = read_audio(path)
        audio_hash = digest(path)
        ready = spans[-1].end_sample if np.array_equal(raw, reference_pcm) else 0
        selections, rows, timings = [], [], []
        for start in range(0, len(raw), window // 2):
            stop = min(start + window, len(raw))
            block = raw[start:stop]
            scores = []
            chosen = None
            if start >= ready and len(block) >= RATE // 4:
                started = perf_counter()
                with torch.inference_mode():
                    tensor = torch.from_numpy(block)[None, :]
                    sources = model(audio_ops.resample(tensor, RATE, args.sample_rate))[0]
                    tracks = audio_ops.resample(sources, args.sample_rate, RATE).cpu().numpy()[:, :len(block)]
                tracks = calibrate_tracks(block, tracks)
                scores = [float(reference @ speaker.embedding(track).reshape(-1))
                          if np.mean(track ** 2) > 1e-6 else None for track in tracks]
                chosen = select_track(scores, minimum=args.minimum, margin=args.margin)
                timings.append((perf_counter() - started) * 1000)
            selections.append((start, tracks[chosen] if chosen is not None else None))
            rows.append(dict(start_sample=start, end_sample=stop, cosine=scores, selected_source=chosen))
            if stop == len(raw):
                break
        audio = assemble_target(raw, selections, window=window)
        output = args.output / f"{path.stem}.target.wav"
        write_audio(output, audio)
        report = dict(audio_sha256=audio_hash, target_sha256=digest(output), model_sha256=model_hashes,
                      reference_sha256=reference_hash, reference_spans_sha256=digest(args.reference_spans),
                      reference_ready_sample=ready, sample_count=len(raw), inference_sample_rate=args.sample_rate,
                      checkpoint_sample_rate=checkpoint["model_args"]["sample_rate"],
                      checkpoint_normalization=checkpoint["model_args"]["norm_type"],
                      runtime={"asteroid": version("asteroid"), "torch": torch.__version__, "cpu_threads": torch.get_num_threads()},
                      offline_window_samples=window, track_level="mixture_l1_peak_limited",
                      minimum=args.minimum, margin=args.margin,
                      block_processing_p95_ms=nearest_rank(timings, .95), windows=rows)
        (args.output / f"{path.stem}.separation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(path.stem, sum(row["selected_source"] is not None for row in rows), len(rows), flush=True)


if __name__ == "__main__":
    main()

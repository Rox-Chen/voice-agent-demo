"""Local SoulX bridge. Audio and state cross a subprocess pipe only."""

import base64
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


STATES = {
    "<|user_idle|>": "idle",
    "<|user_nonidle|>": "speech",
    "<|user_complete|>": "complete",
    "<|user_incomplete|>": "incomplete",
    "<|user_backchannel|>": "backchannel",
}


def block_network(event, _args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError("SoulX replay requires locally provisioned weights and offline inference")


def main():
    if platform.system() != "Linux":
        raise RuntimeError("Official SoulX worker requires Linux with CUDA; this host is " + platform.system())
    source, config, paraformer = map(Path, sys.argv[1:])
    if not (source / "service" / "model.py").is_file() or not config.is_file() or not paraformer.is_dir():
        raise RuntimeError("Provide the official SoulX checkout, configuration and a local Paraformer checkpoint")
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True):
        raise RuntimeError("Use a clean SoulX checkout so model predictions identify exact code")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.chdir(source)
    sys.path.insert(0, str(source))
    sys.addaudithook(block_network)
    with redirect_stdout(sys.stderr):
        import numpy as np
        import torch
        from model import asr
        from modelscope.pipelines import pipeline
        from modelscope.utils.constant import Tasks
        from omegaconf import OmegaConf
        from service.model import TurnModel

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot access CUDA on this host")
        options = OmegaConf.load(config)
        if options.infer_config.asr.model_name != "paraformer":
            raise RuntimeError("The Mandarin replay configuration requires Paraformer")
        if (options.infer_config.input.sample_rate, options.infer_config.input.chunk_size) != (16000, 2560):
            raise RuntimeError("Use SoulX's 16 kHz / 160 ms input configuration")
        paths = [config, Path(options.model_config.init_ckpt_path_lora)]
        for folder in (Path(options.model_config.model_name), Path(options.model_config.glm_tokenizer_path), paraformer):
            paths.extend(file for file in sorted(folder.rglob("*")) if file.is_file())
        weights = {}
        for path in paths:
            with path.open("rb") as file:
                # Relative paths for official weights and a complete local bundle fingerprint.
                weights[str(path)] = hashlib.file_digest(file, "sha256").hexdigest()
        fingerprint = hashlib.sha256(json.dumps(weights, sort_keys=True).encode()).hexdigest()

        class LocalParaformer(asr.ParaformerASR):
            def __init__(self):
                self.asr_pipeline = pipeline(
                    task=Tasks.auto_speech_recognition, model=str(paraformer), device="cuda",
                    disable_pbar=True, disable_update=True,
                )

        class ReplayModel(TurnModel):
            def infer(self, *args):
                result = super().infer(*args)
                self.chunk_state = result[0]
                return result

        asr.ParaformerASR = LocalParaformer
        model = ReplayModel(config_path=str(config))
    print(json.dumps(dict(type="ready", upstream_commit=revision, model_bundle_sha256=fingerprint,
                          torch=torch.__version__, gpu=torch.cuda.get_device_name())), flush=True)
    for row in sys.stdin:
        frame = np.frombuffer(base64.b64decode(row.strip(), validate=True), dtype="<i2").astype(np.float32) / 32768
        model.chunk_state = None
        with redirect_stdout(sys.stderr):
            output = model.process(frame)
        raw = model.chunk_state
        state = STATES.get(raw, "unknown") if raw is not None else "blank"
        if state == "unknown":
            raise RuntimeError(f"Unknown SoulX state: {raw!r}")
        print(json.dumps(dict(state=state, demo_state=output["state"],
                              demo_fallback=output["state"] == "speak" and state != "complete")), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))

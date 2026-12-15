"""Validate a SoulX weight inventory against the official local architecture."""

import argparse
import json
from pathlib import Path
import sys

from voice_demo.soulx_checkpoint import build_modules, checkpoint_inventory, llm_layout, load_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--load-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.source) != bool(args.bundle) or (args.load_checkpoint and not args.source):
        parser.error("Use --source and --bundle together, including for --load-checkpoint")
    with args.prefix.open("rb") as data:
        names, metadata_size = checkpoint_inventory(data.read(1024 * 1024))
    text, adapters = llm_layout(names)
    encoder = {name.removeprefix("glm_tokenizer.") for name in names if name.startswith("glm_tokenizer.")}
    projector = {name.removeprefix("audio_projector.") for name in names if name.startswith("audio_projector.")}
    provided = {"encoder": encoder, "projector": projector, "language_model": set(text)}
    result = {"metadata_bytes": metadata_size, "weight_names": {k: len(v) for k, v in provided.items()},
              "lora_targets": len(adapters), "embedding_alias": "embed_tokens_func.weight" in names}

    if args.source:
        sys.path.insert(0, str(args.source.resolve()))
        modules = build_modules(args.bundle)
        coverage = {}
        for (name, present), module in zip(provided.items(), modules, strict=True):
            expected = set(module.state_dict())
            coverage[name] = {"expected": len(expected), "missing": sorted(expected - present),
                              "unexpected": sorted(present - expected)}
        result["coverage"] = coverage
        result["complete_inventory"] = all(not row["missing"] and not row["unexpected"] for row in coverage.values())
        if args.load_checkpoint:
            if not result["complete_inventory"]:
                raise ValueError("Incomplete checkpoint inventory")
            del modules
            loaded = load_bundle(args.bundle, args.load_checkpoint, device="cpu")
            result["loaded_parameters"] = [sum(p.numel() for p in module.parameters()) for module in loaded]
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

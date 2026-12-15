"""Read and assemble the pinned SoulX single-checkpoint layout for local replay."""

from collections import OrderedDict
from io import BytesIO
import pickletools
import struct


LLM_PREFIX = "llm.base_model.model."
A_SUFFIX = ".lora_A.default.weight"
B_SUFFIX = ".lora_B.default.weight"
ALIAS = "embed_tokens_func.weight"


def checkpoint_inventory(prefix):
    """Inspect the first stored metadata member without deserializing a pickle."""
    if len(prefix) < 30 or prefix[:4] != b"PK\x03\x04":
        raise ValueError("Expected a local ZIP header")
    flags, method = struct.unpack_from("<HH", prefix, 6)
    name_length, extra_length = struct.unpack_from("<HH", prefix, 26)
    member = prefix[30:30 + name_length]
    if flags & 1 or method != 0 or not member.endswith(b"/data.pkl"):
        raise ValueError("Expected an unencrypted, uncompressed PyTorch metadata member")
    metadata = BytesIO(prefix[30 + name_length + extra_length:])
    names = set()
    for opcode, value, _ in pickletools.genops(metadata):
        if opcode.name not in {"BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "UNICODE"}:
            continue
        if value.startswith(("glm_tokenizer.", "audio_projector.", LLM_PREFIX, "embed_tokens_func.")) and (
            value.endswith((".weight", ".bias", ".ema_count", ".ema_weight"))
        ):
            names.add(value)
    return names, metadata.tell()


def llm_layout(names):
    base, adapters = {}, {}
    for key in names:
        if not key.startswith(LLM_PREFIX):
            continue
        name = key[len(LLM_PREFIX):]
        if name.endswith((A_SUFFIX, B_SUFFIX)):
            suffix = A_SUFFIX if name.endswith(A_SUFFIX) else B_SUFFIX
            canonical = name[:-len(suffix)] + ".weight"
            adapters.setdefault(canonical, {})[suffix] = key
        else:
            canonical = name.replace(".base_layer.", ".")
            if canonical in base:
                raise ValueError(f"Duplicate checkpoint parameter {canonical}")
            base[canonical] = key
    for canonical, adapter in adapters.items():
        if canonical not in base or adapter.keys() != {A_SUFFIX, B_SUFFIX}:
            raise ValueError(f"Incomplete LoRA weights for {canonical}")
    return base, adapters


def llm_weights(weights, *, lora_rank=32, lora_alpha=64):
    base, adapters = llm_layout(weights)
    result = {key: weights[value] for key, value in base.items()}
    for name, adapter in adapters.items():
        low = weights[adapter[A_SUFFIX]]
        high = weights[adapter[B_SUFFIX]]
        original = result[name]
        if low.shape != (lora_rank, original.shape[1]) or high.shape != (original.shape[0], lora_rank):
            raise ValueError(f"Unexpected LoRA rank or dimensions for {name}")
        update = high.float() @ low.float()
        result[name] = (original.float() + update * (lora_alpha / lora_rank)).to(original.dtype)
    return result


def build_modules(bundle):
    from accelerate import init_empty_weights
    from model.glm_4_voice.speech_tokenizer.configuration_whisper import WhisperVQConfig
    from model.glm_4_voice.speech_tokenizer.modeling_whisper import WhisperVQEncoder
    from torch import nn
    from transformers import AutoConfig, AutoModelForCausalLM

    acoustic = WhisperVQConfig.from_json_file(str(bundle / "glm-4-voice-tokenizer/config.json"))
    text = AutoConfig.from_pretrained(bundle / "Qwen3-0.6B-expand_vocab_v2", local_files_only=True)
    with init_empty_weights(include_buffers=False):
        encoder = WhisperVQEncoder(acoustic)
        llm = AutoModelForCausalLM.from_config(text, attn_implementation="eager")
        # Keep the layer names and activation order of the upstream projector.
        projector = nn.Sequential(OrderedDict((
            ("linear1", nn.Linear(acoustic.d_model, 2048)), ("relu1", nn.ReLU()),
            ("linear2", nn.Linear(2048, 2048)), ("relu2", nn.ReLU()),
            ("linear3", nn.Linear(2048, text.hidden_size)),
        )))
    return encoder, projector, llm


def load_bundle(bundle, checkpoint, *, device, dtype=None):
    import torch

    encoder, projector, llm = build_modules(bundle)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = checkpoint_data.get("state_dict", checkpoint_data)
    acoustic = {key.removeprefix("glm_tokenizer."): value for key, value in weights.items() if key.startswith("glm_tokenizer.")}
    projection = {key.removeprefix("audio_projector."): value for key, value in weights.items()
                  if key.startswith("audio_projector.")}
    llm_state = llm_weights(weights)
    if ALIAS in weights:
        alias, embedding = weights[ALIAS], llm_state["model.embed_tokens.weight"]
        if alias.data_ptr() != embedding.data_ptr() and not torch.equal(alias, embedding):
            raise ValueError("The checkpoint aliases two different token embedding tables")
    for module, tensors in ((encoder, acoustic), (projector, projection), (llm, llm_state)):
        module.load_state_dict(tensors, strict=True, assign=True)
        module.eval().to(device=device, dtype=dtype)
    return encoder, projector, llm

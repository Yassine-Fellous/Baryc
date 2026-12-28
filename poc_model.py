"""Clean wrapper around vendored Dense MiniMind model and trainable-only safetensors I/O."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from config import TrainingPreset, VENDOR_MINIMIND_DIR, set_seed

if str(VENDOR_MINIMIND_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_MINIMIND_DIR))

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

NON_TRAINABLE_BUFFER_NAMES = ("freqs_cos", "freqs_sin")


def build_minimind_config(preset: TrainingPreset) -> MiniMindConfig:
    """Create a strictly Dense MiniMindConfig from a TrainingPreset."""
    m = preset.model
    if m.use_moe:
        raise ValueError("MoE is disabled in this POC; use_moe must be False.")
    return MiniMindConfig(
        vocab_size=m.vocab_size,
        hidden_size=m.hidden_size,
        num_hidden_layers=m.num_hidden_layers,
        num_attention_heads=m.num_attention_heads,
        num_key_value_heads=m.num_key_value_heads,
        head_dim=m.head_dim,
        intermediate_size=m.intermediate_size,
        max_position_embeddings=m.max_position_embeddings,
        rms_norm_eps=m.rms_norm_eps,
        rope_theta=m.rope_theta,
        dropout=m.dropout,
        use_moe=False,
        tie_word_embeddings=m.tie_word_embeddings,
        flash_attn=m.flash_attn,
    )


def build_model(preset: TrainingPreset, device: torch.device | None = None) -> MiniMindForCausalLM:
    """Instantiate a Dense MiniMindForCausalLM model."""
    cfg = build_minimind_config(preset)
    model = MiniMindForCausalLM(cfg)
    if device is not None:
        model = model.to(device)
    return model


def count_trainable_parameters(model: nn.Module) -> int:
    """Return exact count of unique trainable parameters (tied weights counted once)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract ONLY unique trainable parameters on CPU float32.

    Using `named_parameters()` (remove_duplicate=True by default):
      1. Strictly excludes non-trainable buffers (e.g., RoPE freqs_cos / freqs_sin).
      2. Deduplicates tied weights (embed_tokens.weight & lm_head.weight), which
         prevents safetensors shared-memory serialization errors.
    """
    tensors: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        for forbidden in NON_TRAINABLE_BUFFER_NAMES:
            if forbidden in name:
                raise RuntimeError(f"Non-trainable buffer '{name}' leaked into trainable state dict.")
        tensors[name] = param.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return tensors


def save_trainable_weights(
    model: nn.Module,
    path: Path,
    metadata: dict[str, str] | None = None,
) -> None:
    """Serialize trainable parameters only to a .safetensors file atomically."""
    tensors = get_trainable_state_dict(model)
    save_trainable_dict(tensors, path, metadata=metadata)


def save_trainable_dict(
    tensors: dict[str, torch.Tensor],
    path: Path,
    metadata: dict[str, str] | None = None,
) -> None:
    """Atomically write a dictionary of trainable tensors to .safetensors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_tensors: dict[str, torch.Tensor] = {}
    for name, tensor in tensors.items():
        for forbidden in NON_TRAINABLE_BUFFER_NAMES:
            if forbidden in name:
                raise ValueError(f"Refusing to serialize non-trainable buffer '{name}'.")
        clean_tensors[name] = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    save_file(clean_tensors, str(tmp_path), metadata=metadata)
    os.replace(tmp_path, path)


def load_trainable_weights_dict(path: Path) -> dict[str, torch.Tensor]:
    """Load trainable weights dictionary from .safetensors on CPU."""
    if not path.exists():
        raise FileNotFoundError(f"Safetensors checkpoint not found: {path}")
    tensors = load_file(str(path), device="cpu")
    for name in tensors:
        for forbidden in NON_TRAINABLE_BUFFER_NAMES:
            if forbidden in name:
                raise ValueError(f"Checkpoint '{path}' unexpectedly contains buffer '{name}'.")
    return tensors


def load_trainable_weights(model: MiniMindForCausalLM, path: Path) -> None:
    """Load trainable weights strictly in-place, preserving buffers and weight tying."""
    loaded = load_trainable_weights_dict(path)
    expected_params = {name: p for name, p in model.named_parameters() if p.requires_grad}

    loaded_keys = set(loaded.keys())
    expected_keys = set(expected_params.keys())
    if loaded_keys != expected_keys:
        missing = sorted(expected_keys - loaded_keys)
        extra = sorted(loaded_keys - expected_keys)
        raise ValueError(
            f"Trainable weight key mismatch when loading '{path}'. "
            f"Missing: {missing}; Unexpected: {extra}"
        )

    with torch.no_grad():
        for name, param in expected_params.items():
            src = loaded[name]
            if tuple(src.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape mismatch for '{name}': expected {tuple(param.shape)}, got {tuple(src.shape)}"
                )
            param.data.copy_(src.to(device=param.device, dtype=param.dtype))

    if model.config.tie_word_embeddings:
        if model.model.embed_tokens.weight.data_ptr() != model.lm_head.weight.data_ptr():
            raise RuntimeError("Weight tying between embed_tokens and lm_head was broken on load.")


def init_model_v0(preset: TrainingPreset, output_path: Path, force: bool = True) -> int:
    """Generate deterministic initial checkpoint model_v0.safetensors with fixed seed."""
    if output_path.exists() and not force:
        model = build_model(preset, device=torch.device("cpu"))
        return count_trainable_parameters(model)

    set_seed(preset.seed)
    model = build_model(preset, device=torch.device("cpu"))
    num_params = count_trainable_parameters(model)
    save_trainable_weights(
        model,
        output_path,
        metadata={
            "preset": preset.name,
            "seed": str(preset.seed),
            "trainable_params": str(num_params),
        },
    )
    return num_params

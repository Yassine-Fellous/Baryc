"""Configuration presets and runtime helpers for the MiniMind Local SGD + FedAvg POC."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
VENDOR_MINIMIND_DIR = PROJECT_ROOT / "vendor" / "minimind"
DATA_DIR = PROJECT_ROOT / "data"
EXCHANGE_DIR = PROJECT_ROOT / "exchange"
CHEATER_EXCHANGE_DIR = EXCHANGE_DIR / "cheater_test"

TRAIN_PART1_PATH = DATA_DIR / "train_part1.bin"
TRAIN_PART2_PATH = DATA_DIR / "train_part2.bin"
SECRET_VAL_PATH = DATA_DIR / "secret_val.bin"
DATA_METADATA_PATH = DATA_DIR / "metadata.json"

MODEL_V0_PATH = EXCHANGE_DIR / "model_v0.safetensors"
GLOBAL_CURRENT_PATH = EXCHANGE_DIR / "global_current.safetensors"
RESULTS_PATH = EXCHANGE_DIR / "results.json"


@dataclass(frozen=True)
class ModelPreset:
    vocab_size: int = 256
    hidden_size: int = 192
    num_hidden_layers: int = 4
    num_attention_heads: int = 6
    num_key_value_heads: int = 2
    head_dim: int = 32
    intermediate_size: int = 512
    max_position_embeddings: int = 512
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6
    dropout: float = 0.0
    use_moe: bool = False
    tie_word_embeddings: bool = True
    flash_attn: bool = True


@dataclass(frozen=True)
class TrainingPreset:
    name: str
    model: ModelPreset
    num_workers: int
    local_steps_k: int
    num_rounds: int
    worker_batch_size: int
    seq_len: int
    learning_rate: float
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 42
    eval_batch_size: int = 16
    eval_max_batches: int = 24
    use_amp_fp16: bool = False

    @property
    def baseline_batch_size(self) -> int:
        return self.num_workers * self.worker_batch_size

    @property
    def total_steps(self) -> int:
        return self.num_rounds * self.local_steps_k

    @property
    def tokens_per_worker_step(self) -> int:
        return self.worker_batch_size * self.seq_len

    @property
    def tokens_per_baseline_step(self) -> int:
        return self.baseline_batch_size * self.seq_len

    @property
    def tokens_per_round(self) -> int:
        return self.num_workers * self.local_steps_k * self.worker_batch_size * self.seq_len

    @property
    def total_tokens_budget(self) -> int:
        return self.num_rounds * self.tokens_per_round


PRESETS: dict[str, TrainingPreset] = {
    "local_poc": TrainingPreset(
        name="local_poc",
        model=ModelPreset(
            vocab_size=256,
            hidden_size=192,
            num_hidden_layers=4,
            num_attention_heads=6,
            num_key_value_heads=2,
            head_dim=32,
            intermediate_size=512,
            max_position_embeddings=512,
            dropout=0.0,
            use_moe=False,
            tie_word_embeddings=True,
            flash_attn=True,
        ),
        num_workers=2,
        local_steps_k=25,
        num_rounds=12,
        worker_batch_size=16,
        seq_len=128,
        learning_rate=1e-3,
        weight_decay=0.01,
        grad_clip=1.0,
        seed=42,
        eval_batch_size=16,
        eval_max_batches=24,
        use_amp_fp16=False,
    ),
    "kaggle_t4": TrainingPreset(
        name="kaggle_t4",
        model=ModelPreset(
            vocab_size=256,
            hidden_size=768,
            num_hidden_layers=9,
            num_attention_heads=12,
            num_key_value_heads=4,
            head_dim=64,
            intermediate_size=2432,
            max_position_embeddings=2048,
            dropout=0.0,
            use_moe=False,
            tie_word_embeddings=True,
            flash_attn=True,
        ),
        num_workers=2,
        local_steps_k=50,
        num_rounds=20,
        worker_batch_size=8,
        seq_len=256,
        learning_rate=3e-4,
        weight_decay=0.01,
        grad_clip=1.0,
        seed=42,
        eval_batch_size=8,
        eval_max_batches=32,
        use_amp_fp16=True,
    ),
}


def get_preset(name: str = "local_poc") -> TrainingPreset:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Available presets: {list(PRESETS.keys())}")
    return PRESETS[name]


def resolve_device(preset_name: str = "local_poc") -> torch.device:
    """Resolve compute device with strict CUDA capability >= 7.0 validation for kaggle_t4."""
    if preset_name == "kaggle_t4":
        if not torch.cuda.is_available():
            raise RuntimeError("Preset 'kaggle_t4' requires a CUDA GPU (NVIDIA T4 or newer).")
        major, minor = torch.cuda.get_device_capability(0)
        if (major, minor) < (7, 0):
            raise RuntimeError(
                f"Preset 'kaggle_t4' requires CUDA compute capability >= 7.0, "
                f"but detected {major}.{minor} ({torch.cuda.get_device_name(0)})."
            )
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def sync_device(device: torch.device) -> None:
    """Ensure accurate wall-clock timing on asynchronous accelerators."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

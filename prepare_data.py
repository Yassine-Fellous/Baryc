"""Download TinyShakespeare and produce 3 strictly disjoint binary token splits."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch

from config import (
    DATA_DIR,
    DATA_METADATA_PATH,
    SECRET_VAL_PATH,
    TRAIN_PART1_PATH,
    TRAIN_PART2_PATH,
)

TINYSHAKESPEARE_URLS = [
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "https://raw.githubusercontent.com/jcjohnson/torch-rnn/master/data/tiny-shakespeare.txt",
]
RAW_CORPUS_PATH = DATA_DIR / "tinyshakespeare.txt"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download_corpus(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest

    last_err: Exception | None = None
    for url in TINYSHAKESPEARE_URLS:
        try:
            print(f"[prepare_data] Downloading TinyShakespeare from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "minimind-poc/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            if len(raw) < 100_000:
                raise RuntimeError(f"Downloaded file unexpectedly small ({len(raw)} bytes).")
            dest.write_bytes(raw)
            print(f"[prepare_data] Saved {len(raw):,} bytes to {dest}")
            return dest
        except Exception as exc:  # pragma: no cover - fallback URL path
            last_err = exc
    raise RuntimeError(f"Failed to download TinyShakespeare: {last_err}")


def prepare_splits(force: bool = False) -> dict:
    """Create strictly disjoint train_part1.bin, train_part2.bin, and secret_val.bin."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_exist = all(
        p.exists() for p in (TRAIN_PART1_PATH, TRAIN_PART2_PATH, SECRET_VAL_PATH, DATA_METADATA_PATH)
    )
    if all_exist and not force:
        return json.loads(DATA_METADATA_PATH.read_text(encoding="utf-8"))

    corpus_path = _download_corpus(RAW_CORPUS_PATH)
    raw_bytes = corpus_path.read_bytes()

    # UTF-8 byte-level tokenization (vocab_size = 256): zero corpus-derived vocab => zero leakage.
    tokens = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.uint16)
    total_tokens = int(tokens.shape[0])
    assert int(tokens.max()) < 256, "Byte-level token IDs must be strictly < 256."

    split_1_end = int(total_tokens * 0.45)
    split_2_end = int(total_tokens * 0.90)

    part1 = tokens[0:split_1_end]
    part2 = tokens[split_1_end:split_2_end]
    secret_val = tokens[split_2_end:total_tokens]

    # Strict disjointness & completeness assertions (zero data leakage).
    assert len(part1) + len(part2) + len(secret_val) == total_tokens
    assert np.array_equal(np.concatenate([part1, part2, secret_val]), tokens)
    assert len(part1) > 0 and len(part2) > 0 and len(secret_val) > 0

    part1.tofile(TRAIN_PART1_PATH)
    part2.tofile(TRAIN_PART2_PATH)
    secret_val.tofile(SECRET_VAL_PATH)

    metadata = {
        "corpus": "tinyshakespeare",
        "tokenization": "utf8_byte_level",
        "vocab_size": 256,
        "dtype": "uint16",
        "total_tokens": total_tokens,
        "splits": {
            "train_part1": {
                "path": str(TRAIN_PART1_PATH),
                "start": 0,
                "end": split_1_end,
                "num_tokens": int(len(part1)),
                "sha256": _sha256_bytes(part1.tobytes()),
            },
            "train_part2": {
                "path": str(TRAIN_PART2_PATH),
                "start": split_1_end,
                "end": split_2_end,
                "num_tokens": int(len(part2)),
                "sha256": _sha256_bytes(part2.tobytes()),
            },
            "secret_val": {
                "path": str(SECRET_VAL_PATH),
                "start": split_2_end,
                "end": total_tokens,
                "num_tokens": int(len(secret_val)),
                "sha256": _sha256_bytes(secret_val.tobytes()),
            },
        },
    }
    DATA_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"[prepare_data] Created disjoint splits: "
        f"part1={len(part1):,}, part2={len(part2):,}, secret_val={len(secret_val):,} tokens."
    )
    return metadata


def load_tokens(path: Path) -> np.ndarray:
    """Load a uint16 binary token file into memory."""
    if not path.exists():
        raise FileNotFoundError(f"Token split not found: {path}. Run prepare_data.py first.")
    return np.fromfile(path, dtype=np.uint16)


class DeterministicTokenSampler:
    """Deterministic step-indexed batch sampler over a single token partition.

    Each returned batch has shape (batch_size, seq_len + 1) so MiniMindForCausalLM's
    internal 1-token shift produces exactly `seq_len` predicted target tokens per sequence.
    """

    def __init__(self, tokens: np.ndarray, seq_len: int, batch_size: int, seed: int):
        self.tokens = tokens
        self.seq_len = seq_len
        self.window_len = seq_len + 1
        self.batch_size = batch_size
        self.max_start = len(tokens) - self.window_len
        if self.max_start <= 0:
            raise ValueError(
                f"Partition too small ({len(tokens)} tokens) for seq_len={seq_len}."
            )
        self.seed = seed

    def get_batch(self, step_idx: int) -> torch.Tensor:
        """Deterministically sample batch for a given global step index."""
        rng = np.random.default_rng(self.seed + step_idx * 1_000_003)
        starts = rng.integers(0, self.max_start, size=self.batch_size)
        batch_np = np.stack([self.tokens[s : s + self.window_len] for s in starts], axis=0)
        return torch.from_numpy(batch_np.astype(np.int64))


def get_fixed_val_batches(
    val_tokens: np.ndarray,
    seq_len: int,
    batch_size: int,
    max_batches: int,
) -> list[torch.Tensor]:
    """Build deterministic, non-overlapping fixed batches from secret_val.bin."""
    window_len = seq_len + 1
    num_windows = len(val_tokens) // window_len
    if num_windows < batch_size:
        raise ValueError(
            f"Validation split too small ({len(val_tokens)} tokens) for "
            f"batch_size={batch_size}, seq_len={seq_len}."
        )

    trimmed = val_tokens[: num_windows * window_len].reshape(num_windows, window_len)
    total_full_batches = min(num_windows // batch_size, max_batches)
    batches: list[torch.Tensor] = []
    for b in range(total_full_batches):
        chunk = trimmed[b * batch_size : (b + 1) * batch_size]
        batches.append(torch.from_numpy(chunk.astype(np.int64)))
    return batches


if __name__ == "__main__":
    meta = prepare_splits(force=False)
    print(json.dumps(meta, indent=2))

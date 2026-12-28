"""Stateless Local SGD worker: trains K local steps on its data partition and exports .safetensors."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from config import (
    GLOBAL_CURRENT_PATH,
    TRAIN_PART1_PATH,
    TRAIN_PART2_PATH,
    TrainingPreset,
    get_preset,
    resolve_device,
    set_seed,
    sync_device,
)
from poc_model import build_model, load_trainable_weights, save_trainable_weights
from prepare_data import DeterministicTokenSampler, load_tokens


def run_worker_round(
    worker_id: int,
    partition_path: Path,
    global_weights_path: Path,
    output_weights_path: Path,
    round_idx: int,
    preset: TrainingPreset,
    device: torch.device,
) -> dict:
    """Load global weights, run K local SGD steps on `partition_path`, export updated weights."""
    if round_idx < 1:
        raise ValueError(f"round_idx must be >= 1, got {round_idx}")

    # Deterministic per-(worker, round) seed; worker never accesses secret_val.bin.
    set_seed(preset.seed + worker_id * 1000 + round_idx)

    tokens = load_tokens(partition_path)
    sampler = DeterministicTokenSampler(
        tokens=tokens,
        seq_len=preset.seq_len,
        batch_size=preset.worker_batch_size,
        seed=preset.seed + 10_000 * worker_id,
    )

    model = build_model(preset, device=device)
    load_trainable_weights(model, global_weights_path)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=preset.learning_rate,
        weight_decay=preset.weight_decay,
    )

    use_amp = device.type == "cuda" and preset.use_amp_fp16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    start_step = (round_idx - 1) * preset.local_steps_k
    losses: list[float] = []

    sync_device(device)
    t0 = time.perf_counter()

    for local_step in range(preset.local_steps_k):
        step_idx = start_step + local_step
        batch = sampler.get_batch(step_idx).to(device, non_blocking=False)

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs = model(input_ids=batch, labels=batch)
                loss = outputs.loss
            assert scaler is not None
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), preset.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(input_ids=batch, labels=batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), preset.grad_clip)
            optimizer.step()

        losses.append(float(loss.detach().item()))

    sync_device(device)
    elapsed = time.perf_counter() - t0

    tokens_seen = preset.local_steps_k * preset.worker_batch_size * preset.seq_len
    save_trainable_weights(
        model,
        output_weights_path,
        metadata={
            "worker_id": str(worker_id),
            "round": str(round_idx),
            "local_steps_k": str(preset.local_steps_k),
            "tokens_seen": str(tokens_seen),
        },
    )

    del optimizer, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "worker_id": worker_id,
        "round": round_idx,
        "steps": preset.local_steps_k,
        "tokens_seen": tokens_seen,
        "mean_train_loss": sum(losses) / len(losses),
        "last_train_loss": losses[-1],
        "elapsed_sec": elapsed,
        "output_path": str(output_weights_path),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one local SGD round for a single worker.")
    parser.add_argument("--preset", default="local_poc", choices=["local_poc", "kaggle_t4"])
    parser.add_argument("--worker-id", type=int, required=True, choices=[1, 2])
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--global-weights", type=Path, default=GLOBAL_CURRENT_PATH)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    preset = get_preset(args.preset)
    device = resolve_device(args.preset)
    part_path = TRAIN_PART1_PATH if args.worker_id == 1 else TRAIN_PART2_PATH
    stats = run_worker_round(
        worker_id=args.worker_id,
        partition_path=part_path,
        global_weights_path=args.global_weights,
        output_weights_path=args.output,
        round_idx=args.round,
        preset=preset,
        device=device,
    )
    print(
        f"[worker {stats['worker_id']}] round={stats['round']} "
        f"steps={stats['steps']} tokens={stats['tokens_seen']:,} "
        f"train_loss={stats['mean_train_loss']:.4f} time={stats['elapsed_sec']:.2f}s"
    )

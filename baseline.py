"""Single-machine baseline trainer starting from model_v0.safetensors with exact token parity."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from config import (
    EXCHANGE_DIR,
    MODEL_V0_PATH,
    TRAIN_PART1_PATH,
    TRAIN_PART2_PATH,
    TrainingPreset,
    get_preset,
    resolve_device,
    set_seed,
    sync_device,
)
from orchestrator import DeterministicEvaluator
from poc_model import build_model, load_trainable_weights, save_trainable_weights
from prepare_data import DeterministicTokenSampler, load_tokens

BASELINE_FINAL_PATH = EXCHANGE_DIR / "baseline_final.safetensors"


def run_baseline(
    preset: TrainingPreset,
    device: torch.device,
    v0_path: Path = MODEL_V0_PATH,
    evaluator: DeterministicEvaluator | None = None,
) -> dict:
    """Train single-machine baseline on part1 ∪ part2 with identical token budget & step count."""
    set_seed(preset.seed)
    evaluator = evaluator or DeterministicEvaluator(preset, device)

    part1_tokens = load_tokens(TRAIN_PART1_PATH)
    part2_tokens = load_tokens(TRAIN_PART2_PATH)

    # Exact same samplers and per-step batches as Worker 1 + Worker 2 combined, zero boundary crossing.
    sampler_p1 = DeterministicTokenSampler(
        tokens=part1_tokens,
        seq_len=preset.seq_len,
        batch_size=preset.worker_batch_size,
        seed=preset.seed + 10_000 * 1,
    )
    sampler_p2 = DeterministicTokenSampler(
        tokens=part2_tokens,
        seq_len=preset.seq_len,
        batch_size=preset.worker_batch_size,
        seed=preset.seed + 10_000 * 2,
    )

    model = build_model(preset, device=device)
    load_trainable_weights(model, v0_path)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=preset.learning_rate,
        weight_decay=preset.weight_decay,
    )

    use_amp = device.type == "cuda" and preset.use_amp_fp16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    init_val_loss = evaluator.evaluate_model(model)
    curve: list[dict] = [
        {
            "round_equiv": 0,
            "step": 0,
            "tokens_seen": 0,
            "val_loss": init_val_loss,
            "mean_train_loss": None,
        }
    ]

    tokens_seen = 0
    train_time_sec = 0.0
    t_total_start = time.perf_counter()

    model.train()
    window_train_losses: list[float] = []

    for step_idx in range(preset.total_steps):
        sync_device(device)
        t_step = time.perf_counter()

        batch_1 = sampler_p1.get_batch(step_idx)
        batch_2 = sampler_p2.get_batch(step_idx)
        batch = torch.cat([batch_1, batch_2], dim=0).to(device, non_blocking=False)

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

        sync_device(device)
        train_time_sec += time.perf_counter() - t_step

        window_train_losses.append(float(loss.detach().item()))
        tokens_seen += batch.shape[0] * (batch.shape[1] - 1)

        completed_steps = step_idx + 1
        if completed_steps % preset.local_steps_k == 0:
            round_equiv = completed_steps // preset.local_steps_k
            val_loss = evaluator.evaluate_model(model)
            mean_tr = sum(window_train_losses) / len(window_train_losses)
            window_train_losses.clear()
            curve.append(
                {
                    "round_equiv": round_equiv,
                    "step": completed_steps,
                    "tokens_seen": tokens_seen,
                    "val_loss": val_loss,
                    "mean_train_loss": mean_tr,
                }
            )
            print(
                f"[baseline] round_equiv={round_equiv:2d}/{preset.num_rounds} "
                f"step={completed_steps:3d}/{preset.total_steps} "
                f"tokens={tokens_seen:,} train_loss={mean_tr:.4f} val_loss={val_loss:.4f}"
            )
            model.train()

    total_time_sec = time.perf_counter() - t_total_start
    save_trainable_weights(
        model,
        BASELINE_FINAL_PATH,
        metadata={
            "role": "baseline_final",
            "tokens_seen": str(tokens_seen),
            "final_val_loss": f"{curve[-1]['val_loss']:.6f}",
        },
    )

    best_val_loss = min(pt["val_loss"] for pt in curve)
    del optimizer, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "init_val_loss": init_val_loss,
        "final_val_loss": curve[-1]["val_loss"],
        "best_val_loss": best_val_loss,
        "tokens_seen": tokens_seen,
        "total_steps": preset.total_steps,
        "train_time_sec": train_time_sec,
        "total_time_sec": total_time_sec,
        "curve": curve,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run single-machine MiniMind baseline.")
    parser.add_argument("--preset", default="local_poc", choices=["local_poc", "kaggle_t4"])
    args = parser.parse_args()
    preset = get_preset(args.preset)
    device = resolve_device(args.preset)
    res = run_baseline(preset, device)
    print(
        f"[baseline] Done: final_val_loss={res['final_val_loss']:.4f}, "
        f"tokens={res['tokens_seen']:,}, time={res['total_time_sec']:.2f}s"
    )

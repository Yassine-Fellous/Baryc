"""Orchestrator: deterministic secret validation, trainable-only FedAvg, gating, and cheater test."""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import torch

from config import (
    CHEATER_EXCHANGE_DIR,
    GLOBAL_CURRENT_PATH,
    SECRET_VAL_PATH,
    TRAIN_PART1_PATH,
    TrainingPreset,
    sync_device,
)
from poc_model import (
    build_model,
    load_trainable_weights,
    load_trainable_weights_dict,
    save_trainable_dict,
)
from prepare_data import get_fixed_val_batches, load_tokens


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DeterministicEvaluator:
    """Strictly deterministic evaluator on fixed non-overlapping batches of secret_val.bin."""

    def __init__(
        self,
        preset: TrainingPreset,
        device: torch.device,
        val_path: Path = SECRET_VAL_PATH,
    ):
        self.preset = preset
        self.device = device
        val_tokens = load_tokens(val_path)
        self.val_batches = get_fixed_val_batches(
            val_tokens=val_tokens,
            seq_len=preset.seq_len,
            batch_size=preset.eval_batch_size,
            max_batches=preset.eval_max_batches,
        )
        self.num_eval_tokens = sum(
            batch.shape[0] * (batch.shape[1] - 1) for batch in self.val_batches
        )
        self._model = build_model(preset, device=device)

    def evaluate_model(self, model: torch.nn.Module) -> float:
        """Compute deterministic token-weighted cross-entropy loss on secret_val.bin."""
        was_training = model.training
        model.eval()
        total_loss_sum = 0.0
        total_tokens = 0

        with torch.no_grad():
            for batch in self.val_batches:
                batch_dev = batch.to(self.device, non_blocking=False)
                outputs = model(input_ids=batch_dev, labels=batch_dev)
                loss_val = float(outputs.loss.detach().cpu().item())
                if not math.isfinite(loss_val):
                    if was_training:
                        model.train()
                    return float("inf")
                n_tokens = batch_dev.shape[0] * (batch_dev.shape[1] - 1)
                total_loss_sum += loss_val * n_tokens
                total_tokens += n_tokens

        sync_device(self.device)
        if was_training:
            model.train()
        return total_loss_sum / total_tokens

    def evaluate_checkpoint(self, checkpoint_path: Path) -> float:
        """Load trainable weights from checkpoint_path and evaluate deterministically."""
        load_trainable_weights(self._model, checkpoint_path)
        return self.evaluate_model(self._model)

    def verify_determinism(self, checkpoint_path: Path) -> tuple[float, float]:
        """Verify two consecutive evaluations of the same checkpoint produce identical loss."""
        loss_a = self.evaluate_checkpoint(checkpoint_path)
        loss_b = self.evaluate_checkpoint(checkpoint_path)
        if loss_a != loss_b:
            raise RuntimeError(
                f"Non-deterministic evaluation detected: {loss_a:.12f} != {loss_b:.12f}"
            )
        return loss_a, loss_b


def fedavg_weights(worker_paths: list[Path]) -> dict[str, torch.Tensor]:
    """Average trainable parameters across worker checkpoints (FedAvg in float64 precision)."""
    if not worker_paths:
        raise ValueError("worker_paths must be non-empty.")

    state_dicts = [load_trainable_weights_dict(p) for p in worker_paths]
    ref_keys = set(state_dicts[0].keys())

    for idx, sd in enumerate(state_dicts[1:], start=2):
        if set(sd.keys()) != ref_keys:
            raise ValueError(f"Worker {idx} checkpoint keys do not match Worker 1.")

    n = float(len(state_dicts))
    averaged: dict[str, torch.Tensor] = {}
    for key in sorted(ref_keys):
        ref_shape = state_dicts[0][key].shape
        acc = torch.zeros(ref_shape, dtype=torch.float64)
        for sd in state_dicts:
            if sd[key].shape != ref_shape:
                raise ValueError(
                    f"Shape mismatch on '{key}': expected {ref_shape}, got {sd[key].shape}"
                )
            acc += sd[key].to(torch.float64)
        averaged[key] = (acc / n).to(torch.float32).contiguous()
    return averaged


def _all_finite(tensors: dict[str, torch.Tensor]) -> bool:
    return all(bool(torch.isfinite(t).all().item()) for t in tensors.values())


class Orchestrator:
    """Manages global checkpoint, FedAvg aggregation, and strict secret-val acceptance."""

    def __init__(
        self,
        preset: TrainingPreset,
        device: torch.device,
        evaluator: DeterministicEvaluator | None = None,
        global_path: Path = GLOBAL_CURRENT_PATH,
    ):
        self.preset = preset
        self.device = device
        self.evaluator = evaluator or DeterministicEvaluator(preset, device)
        self.global_path = global_path
        self.best_loss: float = float("inf")
        self.history: list[dict] = []

    def initialize_from(self, v0_path: Path) -> float:
        """Initialize global_current.safetensors from model_v0.safetensors and record v0 loss."""
        v0_tensors = load_trainable_weights_dict(v0_path)
        save_trainable_dict(v0_tensors, self.global_path, metadata={"round": "0", "source": "v0"})
        self.best_loss = self.evaluator.evaluate_checkpoint(self.global_path)
        self.history = [
            {
                "round": 0,
                "tokens_seen": 0,
                "candidate_loss": self.best_loss,
                "best_loss": self.best_loss,
                "accepted": True,
                "eval_time_sec": 0.0,
            }
        ]
        return self.best_loss

    def aggregate_and_validate(
        self,
        round_idx: int,
        worker_paths: list[Path],
        candidate_path: Path | None = None,
        cumulative_tokens: int = 0,
    ) -> dict:
        """Run FedAvg over worker checkpoints, evaluate on secret_val, accept iff new_loss < best_loss."""
        t0 = time.perf_counter()
        avg_weights = fedavg_weights(worker_paths)

        cand_path = candidate_path or (self.global_path.parent / f"candidate_round_{round_idx}.safetensors")
        best_before = self.best_loss

        if not _all_finite(avg_weights):
            new_loss = float("inf")
        else:
            save_trainable_dict(avg_weights, cand_path, metadata={"round": str(round_idx)})
            new_loss = self.evaluator.evaluate_checkpoint(cand_path)

        accepted = math.isfinite(new_loss) and (new_loss < self.best_loss)
        if accepted:
            self.best_loss = new_loss
            save_trainable_dict(
                avg_weights,
                self.global_path,
                metadata={"round": str(round_idx), "val_loss": f"{new_loss:.6f}"},
            )

        elapsed = time.perf_counter() - t0
        record = {
            "round": round_idx,
            "tokens_seen": cumulative_tokens,
            "candidate_loss": new_loss,
            "best_loss_before": best_before,
            "best_loss": self.best_loss,
            "delta_loss": new_loss - best_before if math.isfinite(new_loss) else float("inf"),
            "accepted": accepted,
            "orch_time_sec": elapsed,
        }
        self.history.append(record)
        return record


def run_cheater_test(
    preset: TrainingPreset,
    device: torch.device,
    v0_path: Path,
    evaluator: DeterministicEvaluator | None = None,
    noise_std: float = 1.5,
) -> dict:
    """Verify that a corrupted/noisy worker submission is strictly rejected by the orchestrator.

    Runs in isolated `exchange/cheater_test/` so the main benchmark state is untouched.
    """
    from worker import run_worker_round

    CHEATER_EXCHANGE_DIR.mkdir(parents=True, exist_ok=True)
    test_global_path = CHEATER_EXCHANGE_DIR / "global_current.safetensors"
    honest_path = CHEATER_EXCHANGE_DIR / "worker_1_honest.safetensors"
    cheater_path = CHEATER_EXCHANGE_DIR / "worker_2_cheater.safetensors"
    candidate_path = CHEATER_EXCHANGE_DIR / "candidate_cheater_round.safetensors"

    orch = Orchestrator(
        preset=preset,
        device=device,
        evaluator=evaluator,
        global_path=test_global_path,
    )
    ref_loss = orch.initialize_from(v0_path)
    checksum_before = sha256_file(test_global_path)

    # Worker 1: honest local training on train_part1.bin
    run_worker_round(
        worker_id=1,
        partition_path=TRAIN_PART1_PATH,
        global_weights_path=test_global_path,
        output_weights_path=honest_path,
        round_idx=1,
        preset=preset,
        device=device,
    )
    honest_loss = orch.evaluator.evaluate_checkpoint(honest_path)

    # Worker 2: malicious/corrupted submission (large Gaussian noise injected into trainable weights)
    base_weights = load_trainable_weights_dict(test_global_path)
    gen = torch.Generator(device="cpu").manual_seed(preset.seed + 9999)
    corrupted_weights = {
        name: tensor + torch.randn(tensor.shape, generator=gen, dtype=torch.float32) * noise_std
        for name, tensor in base_weights.items()
    }
    save_trainable_dict(corrupted_weights, cheater_path, metadata={"role": "cheater"})
    cheater_loss = orch.evaluator.evaluate_checkpoint(cheater_path)

    # Orchestrator aggregates (honest + cheater) and validates on secret_val.bin
    decision = orch.aggregate_and_validate(
        round_idx=1,
        worker_paths=[honest_path, cheater_path],
        candidate_path=candidate_path,
        cumulative_tokens=0,
    )
    checksum_after = sha256_file(test_global_path)

    assert decision["accepted"] is False, (
        f"Cheater test FAILED: corrupted FedAvg update was unexpectedly accepted "
        f"(candidate_loss={decision['candidate_loss']:.4f} vs ref_loss={ref_loss:.4f})."
    )
    assert decision["best_loss"] == ref_loss, "best_loss must remain unchanged after rejection."
    assert checksum_before == checksum_after, "global_current.safetensors was modified despite rejection!"

    return {
        "passed": True,
        "ref_loss": ref_loss,
        "honest_worker_loss": honest_loss,
        "cheater_worker_loss": cheater_loss,
        "fedavg_candidate_loss": decision["candidate_loss"],
        "accepted": decision["accepted"],
        "global_checksum_unchanged": checksum_before == checksum_after,
    }

"""End-to-end POC runner: data prep, baseline, cheater test, distributed FedAvg, and comparison report."""

from __future__ import annotations

import argparse
import json
import time

from baseline import run_baseline
from config import (
    EXCHANGE_DIR,
    GLOBAL_CURRENT_PATH,
    MODEL_V0_PATH,
    RESULTS_PATH,
    TRAIN_PART1_PATH,
    TRAIN_PART2_PATH,
    TrainingPreset,
    get_preset,
    resolve_device,
)
from orchestrator import DeterministicEvaluator, Orchestrator, run_cheater_test
from poc_model import init_model_v0
from prepare_data import prepare_splits
from worker import run_worker_round


def run_distributed_simulation(
    preset: TrainingPreset,
    device,
    evaluator: DeterministicEvaluator,
) -> dict:
    """Simulate 2-worker Local SGD + FedAvg with strict secret-val gating via ./exchange/."""
    orch = Orchestrator(
        preset=preset,
        device=device,
        evaluator=evaluator,
        global_path=GLOBAL_CURRENT_PATH,
    )
    init_val_loss = orch.initialize_from(MODEL_V0_PATH)

    total_tokens_seen = 0
    seq_wall_time_sec = 0.0
    sim_parallel_wall_time_sec = 0.0
    worker_train_time_sum_sec = 0.0
    round_details: list[dict] = []

    t_sim_start = time.perf_counter()

    for r in range(1, preset.num_rounds + 1):
        w1_out = EXCHANGE_DIR / f"worker_1_round_{r}.safetensors"
        w2_out = EXCHANGE_DIR / f"worker_2_round_{r}.safetensors"

        w1_stats = run_worker_round(
            worker_id=1,
            partition_path=TRAIN_PART1_PATH,
            global_weights_path=GLOBAL_CURRENT_PATH,
            output_weights_path=w1_out,
            round_idx=r,
            preset=preset,
            device=device,
        )
        w2_stats = run_worker_round(
            worker_id=2,
            partition_path=TRAIN_PART2_PATH,
            global_weights_path=GLOBAL_CURRENT_PATH,
            output_weights_path=w2_out,
            round_idx=r,
            preset=preset,
            device=device,
        )

        round_tokens = w1_stats["tokens_seen"] + w2_stats["tokens_seen"]
        total_tokens_seen += round_tokens
        worker_train_time_sum_sec += w1_stats["elapsed_sec"] + w2_stats["elapsed_sec"]

        decision = orch.aggregate_and_validate(
            round_idx=r,
            worker_paths=[w1_out, w2_out],
            cumulative_tokens=total_tokens_seen,
        )

        round_sim_parallel = max(w1_stats["elapsed_sec"], w2_stats["elapsed_sec"]) + decision["orch_time_sec"]
        sim_parallel_wall_time_sec += round_sim_parallel

        status = "ACCEPTED" if decision["accepted"] else "REJECTED"
        print(
            f"[dist]     round={r:2d}/{preset.num_rounds} "
            f"tokens={total_tokens_seen:,} "
            f"w1_tr={w1_stats['mean_train_loss']:.4f} w2_tr={w2_stats['mean_train_loss']:.4f} "
            f"cand_val={decision['candidate_loss']:.4f} best_val={decision['best_loss']:.4f} "
            f"[{status}]"
        )
        round_details.append(
            {
                "round": r,
                "tokens_seen": total_tokens_seen,
                "worker_1": w1_stats,
                "worker_2": w2_stats,
                "orchestrator": decision,
                "sim_parallel_sec": round_sim_parallel,
            }
        )

    seq_wall_time_sec = time.perf_counter() - t_sim_start
    accepted_rounds = sum(1 for rd in round_details if rd["orchestrator"]["accepted"])
    acceptance_rate = accepted_rounds / preset.num_rounds

    return {
        "init_val_loss": init_val_loss,
        "final_val_loss": orch.best_loss,
        "tokens_seen": total_tokens_seen,
        "accepted_rounds": accepted_rounds,
        "total_rounds": preset.num_rounds,
        "acceptance_rate": acceptance_rate,
        "seq_wall_time_sec": seq_wall_time_sec,
        "sim_parallel_wall_time_sec": sim_parallel_wall_time_sec,
        "worker_train_time_sum_sec": worker_train_time_sum_sec,
        "history": orch.history,
        "rounds": round_details,
    }


def _print_comparison_report(
    preset: TrainingPreset,
    device,
    num_params: int,
    baseline_res: dict,
    cheater_res: dict,
    dist_res: dict,
) -> None:
    loss_gap = dist_res["final_val_loss"] - baseline_res["final_val_loss"]
    rel_gap_pct = (loss_gap / baseline_res["final_val_loss"]) * 100.0

    print("\n" + "=" * 78)
    print(f"MINIMIND POC BENCHMARK REPORT  |  preset={preset.name}  |  device={device}")
    print("=" * 78)
    print(f"Trainable parameters : {num_params:,} (Dense MiniMind, tie_word_embeddings=True)")
    print(
        f"Hyperparameters      : R={preset.num_rounds} rounds, K={preset.local_steps_k} local steps, "
        f"B_worker={preset.worker_batch_size}, B_baseline={preset.baseline_batch_size}, "
        f"S={preset.seq_len}, lr={preset.learning_rate}, seed={preset.seed}"
    )
    print(
        f"Token budget parity  : baseline={baseline_res['tokens_seen']:,} == "
        f"distributed={dist_res['tokens_seen']:,} (diff=0)"
    )

    print("\n--- Automatic Cheater Test (Isolated) ---")
    print(
        f"Ref loss={cheater_res['ref_loss']:.4f} | Honest W1={cheater_res['honest_worker_loss']:.4f} | "
        f"Cheater W2={cheater_res['cheater_worker_loss']:.4f} | "
        f"FedAvg cand={cheater_res['fedavg_candidate_loss']:.4f} -> "
        f"REJECTED={'YES' if not cheater_res['accepted'] else 'NO'} "
        f"(global intact={cheater_res['global_checksum_unchanged']})"
    )

    print("\n--- Convergence & Timing Comparison ---")
    header = f"{'Metric':<34} | {'Baseline (1-node)':>18} | {'Distributed (2W FedAvg)':>22}"
    print(header)
    print("-" * len(header))
    print(
        f"{'Initial val loss (model_v0)':<34} | {baseline_res['init_val_loss']:>18.4f} | "
        f"{dist_res['init_val_loss']:>22.4f}"
    )
    print(
        f"{'Final val loss (secret_val.bin)':<34} | {baseline_res['final_val_loss']:>18.4f} | "
        f"{dist_res['final_val_loss']:>22.4f}"
    )
    print(
        f"{'Loss gap (Dist - Base)':<34} | {'—':>18} | "
        f"{loss_gap:>+13.4f} ({rel_gap_pct:+.2f}%)"
    )
    print(
        f"{'Total tokens seen':<34} | {baseline_res['tokens_seen']:>18,} | "
        f"{dist_res['tokens_seen']:>22,}"
    )
    print(
        f"{'Wall-clock time (actual local)':<34} | {baseline_res['total_time_sec']:>17.2f}s | "
        f"{dist_res['seq_wall_time_sec']:>21.2f}s"
    )
    print(
        f"{'Wall-clock (sim. 2x parallel)':<34} | {baseline_res['total_time_sec']:>17.2f}s | "
        f"{dist_res['sim_parallel_wall_time_sec']:>21.2f}s"
    )
    print(
        f"{'Round acceptance rate':<34} | {'N/A':>18} | "
        f"{dist_res['accepted_rounds']}/{dist_res['total_rounds']} ({dist_res['acceptance_rate']*100:.1f}%)"
    )

    print("\n--- Per-Round Validation Loss Curve (secret_val.bin) ---")
    print(f"{'Round':>5} | {'Tokens':>10} | {'Baseline Val':>12} | {'FedAvg Cand':>12} | {'Global Best':>12} | {'Gate':>8}")
    print("-" * 72)
    for idx in range(len(baseline_res["curve"])):
        b_pt = baseline_res["curve"][idx]
        d_pt = dist_res["history"][idx]
        gate = "INIT" if idx == 0 else ("ACCEPT" if d_pt["accepted"] else "REJECT")
        print(
            f"{idx:>5d} | {b_pt['tokens_seen']:>10,} | {b_pt['val_loss']:>12.4f} | "
            f"{d_pt['candidate_loss']:>12.4f} | {d_pt['best_loss']:>12.4f} | {gate:>8}"
        )
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full MiniMind Local SGD + FedAvg POC.")
    parser.add_argument("--preset", default="local_poc", choices=["local_poc", "kaggle_t4"])
    parser.add_argument("--force-data", action="store_true", help="Regenerate data splits.")
    args = parser.parse_args()

    t_overall = time.perf_counter()
    preset = get_preset(args.preset)
    device = resolve_device(args.preset)
    EXCHANGE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[run_poc] Preset={preset.name} | Device={device}")

    # 1. Prepare strictly disjoint data splits (if absent or forced)
    data_meta = prepare_splits(force=args.force_data)

    # 2. Initialize deterministic shared model_v0.safetensors
    num_params = init_model_v0(preset, MODEL_V0_PATH, force=True)
    print(f"[run_poc] Initialized {MODEL_V0_PATH} ({num_params:,} trainable params)")

    # 3. Build deterministic secret evaluator and verify bitwise repeatability
    evaluator = DeterministicEvaluator(preset, device)
    v0_loss_a, v0_loss_b = evaluator.verify_determinism(MODEL_V0_PATH)
    print(
        f"[run_poc] Deterministic eval verified on secret_val.bin "
        f"({evaluator.num_eval_tokens:,} eval tokens, v0_loss={v0_loss_a:.6f} == {v0_loss_b:.6f})"
    )

    # 4. Run single-machine baseline
    print("\n[run_poc] === Step 1/3: Running single-machine baseline ===")
    baseline_res = run_baseline(preset, device, v0_path=MODEL_V0_PATH, evaluator=evaluator)

    # 5. Run automatic cheater test (isolated in exchange/cheater_test/)
    print("\n[run_poc] === Step 2/3: Running automatic cheater rejection test ===")
    cheater_res = run_cheater_test(preset, device, v0_path=MODEL_V0_PATH, evaluator=evaluator)
    print(
        f"[run_poc] Cheater test PASSED: ref={cheater_res['ref_loss']:.4f}, "
        f"cand={cheater_res['fedavg_candidate_loss']:.4f}, accepted={cheater_res['accepted']}"
    )

    # 6. Run distributed Local SGD + FedAvg simulation
    print("\n[run_poc] === Step 3/3: Running 2-worker Local SGD + FedAvg simulation ===")
    dist_res = run_distributed_simulation(preset, device, evaluator=evaluator)

    # 7. Strict exact token budget assertion
    assert baseline_res["tokens_seen"] == dist_res["tokens_seen"] == preset.total_tokens_budget, (
        f"Token budget mismatch: baseline={baseline_res['tokens_seen']}, "
        f"dist={dist_res['tokens_seen']}, expected={preset.total_tokens_budget}"
    )

    overall_sec = time.perf_counter() - t_overall

    # 8. Persist structured results
    summary_payload = {
        "preset": preset.name,
        "device": str(device),
        "trainable_params": num_params,
        "overall_wall_time_sec": overall_sec,
        "data_metadata": data_meta,
        "baseline": baseline_res,
        "cheater_test": cheater_res,
        "distributed": dist_res,
    }
    RESULTS_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # 9. Print final comparison table
    _print_comparison_report(preset, device, num_params, baseline_res, cheater_res, dist_res)
    print(f"\n[run_poc] Overall wall-clock time: {overall_sec:.2f}s | Results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

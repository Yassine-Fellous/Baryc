"""V2 Decentralized FastAPI Orchestrator (runs on Mac M3, keeps secret_val.bin strictly private)."""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import time
from dataclasses import replace
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from config import (
    EXCHANGE_DIR,
    TRAIN_PART1_PATH,
    TRAIN_PART2_PATH,
    TrainingPreset,
    get_preset,
    resolve_device,
)
from orchestrator import DeterministicEvaluator, Orchestrator
from poc_model import init_model_v0
from prepare_data import prepare_splits

V2_EXCHANGE_DIR = EXCHANGE_DIR / "v2"
V2_RESULTS_PATH = V2_EXCHANGE_DIR / "v2_results.json"


def create_app(
    preset: TrainingPreset,
    token: str,
    exchange_dir: Path = V2_EXCHANGE_DIR,
) -> FastAPI:
    """Create the FastAPI orchestrator app keeping secret_val.bin strictly local."""
    exchange_dir.mkdir(parents=True, exist_ok=True)
    prepare_splits(force=False)

    # Orchestrator always runs on the local Mac M3 (mps/cpu), even if remote workers use CUDA T4.
    orch_device = resolve_device("local_poc")
    v0_path = exchange_dir / "model_v0.safetensors"
    global_path = exchange_dir / "global_current.safetensors"

    num_params = init_model_v0(preset, v0_path, force=True)
    evaluator = DeterministicEvaluator(preset, orch_device)
    orch = Orchestrator(preset=preset, device=orch_device, evaluator=evaluator, global_path=global_path)
    init_loss = orch.initialize_from(v0_path)

    print(
        f"[V2-OCH] Initialized on {orch_device} | preset={preset.name} | "
        f"params={num_params:,} | rounds={preset.num_rounds} | K={preset.local_steps_k} | "
        f"v0_val_loss={init_loss:.4f}",
        flush=True,
    )

    state = {
        "preset_name": preset.name,
        "num_workers": preset.num_workers,
        "local_steps_k": preset.local_steps_k,
        "target_rounds": preset.num_rounds,
        "current_round": 1,
        "done": False,
        "started_at": time.perf_counter(),
        "total_tokens_seen": 0,
        "pending_uploads": {},  # worker_id -> {path, tokens_seen, mean_train_loss, elapsed_sec, worker_device}
        "round_records": [],
    }
    lock = asyncio.Lock()

    app = FastAPI(title="MiniMind V2 Decentralized Orchestrator")

    def verify_token(x_worker_token: str = Header(..., alias="X-Worker-Token")) -> None:
        if not secrets.compare_digest(x_worker_token, token):
            raise HTTPException(status_code=401, detail="Invalid worker token.")

    @app.get("/health")
    async def health() -> dict:
        return {"ok": True, "preset": preset.name, "done": state["done"]}

    @app.get("/status", dependencies=[Depends(verify_token)])
    async def status() -> dict:
        async with lock:
            return {
                "preset": state["preset_name"],
                "num_workers": state["num_workers"],
                "local_steps_k": state["local_steps_k"],
                "target_rounds": state["target_rounds"],
                "current_round": state["current_round"],
                "received_workers": sorted(state["pending_uploads"].keys()),
                "best_loss": orch.best_loss,
                "total_tokens_seen": state["total_tokens_seen"],
                "done": state["done"],
                "history": orch.history,
            }

    @app.get("/data/part/{worker_id}", dependencies=[Depends(verify_token)])
    async def download_partition(worker_id: int) -> FileResponse:
        # Strictly serves ONLY public training partitions — NEVER secret_val.bin.
        if worker_id == 1:
            path = TRAIN_PART1_PATH
        elif worker_id == 2:
            path = TRAIN_PART2_PATH
        else:
            raise HTTPException(status_code=404, detail="Unknown worker partition.")
        return FileResponse(path=str(path), media_type="application/octet-stream", filename=path.name)

    @app.get("/weights/global", dependencies=[Depends(verify_token)])
    async def download_global_weights() -> FileResponse:
        async with lock:
            headers = {
                "X-Round": str(state["current_round"]),
                "X-Best-Loss": f"{orch.best_loss:.6f}",
            }
            return FileResponse(
                path=str(global_path),
                media_type="application/octet-stream",
                filename="global_current.safetensors",
                headers=headers,
            )

    @app.post("/weights/submit/{worker_id}", dependencies=[Depends(verify_token)])
    async def submit_worker_weights(
        worker_id: int,
        round_idx: int = Query(..., ge=1),
        tokens_seen: int = Query(..., ge=0),
        mean_train_loss: float = Query(...),
        elapsed_sec: float = Query(..., ge=0.0),
        worker_device: str = Query("unknown"),
        file: UploadFile = File(...),
    ) -> dict:
        if worker_id not in range(1, preset.num_workers + 1):
            raise HTTPException(status_code=400, detail=f"Invalid worker_id {worker_id}.")

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded weights file is empty.")

        async with lock:
            if state["done"]:
                return {"status": "already_done", "done": True, "best_loss": orch.best_loss}
            if round_idx != state["current_round"]:
                raise HTTPException(
                    status_code=409,
                    detail=f"Round mismatch: worker submitted round {round_idx}, orchestrator expects {state['current_round']}.",
                )

            out_path = exchange_dir / f"worker_{worker_id}_round_{round_idx}.safetensors"
            out_path.write_bytes(raw_bytes)
            state["pending_uploads"][worker_id] = {
                "path": out_path,
                "tokens_seen": tokens_seen,
                "mean_train_loss": mean_train_loss,
                "elapsed_sec": elapsed_sec,
                "worker_device": worker_device,
                "upload_bytes": len(raw_bytes),
            }
            print(
                f"[V2-OCH] Received worker {worker_id} ({worker_device}) for round {round_idx}: "
                f"train_loss={mean_train_loss:.4f}, train_time={elapsed_sec:.2f}s, "
                f"size={len(raw_bytes)/1e6:.2f}MB "
                f"({len(state['pending_uploads'])}/{preset.num_workers})",
                flush=True,
            )

            if len(state["pending_uploads"]) < preset.num_workers:
                return {
                    "status": "waiting_for_peers",
                    "round_idx": round_idx,
                    "received_workers": sorted(state["pending_uploads"].keys()),
                    "aggregated": False,
                }

            # All workers arrived -> run FedAvg + deterministic secret_val.bin validation on Mac M3.
            ordered_ids = sorted(state["pending_uploads"].keys())
            worker_paths = [state["pending_uploads"][wid]["path"] for wid in ordered_ids]
            round_tokens = sum(state["pending_uploads"][wid]["tokens_seen"] for wid in ordered_ids)
            state["total_tokens_seen"] += round_tokens

            decision = orch.aggregate_and_validate(
                round_idx=round_idx,
                worker_paths=worker_paths,
                cumulative_tokens=state["total_tokens_seen"],
            )
            gate_str = "ACCEPTED" if decision["accepted"] else "REJECTED"
            print(
                f"[V2-OCH] Round {round_idx}/{preset.num_rounds} aggregated on {orch_device} | "
                f"tokens={state['total_tokens_seen']:,} | cand_val={decision['candidate_loss']:.4f} | "
                f"best_val={decision['best_loss']:.4f} | [{gate_str}]",
                flush=True,
            )

            workers_meta = {
                str(wid): {k: (str(v) if isinstance(v, Path) else v) for k, v in info.items()}
                for wid, info in state["pending_uploads"].items()
            }
            state["round_records"].append(
                {
                    "round": round_idx,
                    "tokens_seen": state["total_tokens_seen"],
                    "workers": workers_meta,
                    "orchestrator": decision,
                }
            )
            state["pending_uploads"].clear()

            if round_idx >= preset.num_rounds:
                state["done"] = True
                wall_sec = time.perf_counter() - state["started_at"]
                accepted_cnt = sum(1 for r in state["round_records"] if r["orchestrator"]["accepted"])
                summary = {
                    "mode": "v2_decentralized_http",
                    "preset": preset.name,
                    "orchestrator_device": str(orch_device),
                    "trainable_params": num_params,
                    "rounds": preset.num_rounds,
                    "local_steps_k": preset.local_steps_k,
                    "init_val_loss": init_loss,
                    "final_val_loss": orch.best_loss,
                    "total_tokens_seen": state["total_tokens_seen"],
                    "accepted_rounds": accepted_cnt,
                    "acceptance_rate": accepted_cnt / preset.num_rounds,
                    "wall_time_sec": wall_sec,
                    "history": orch.history,
                    "round_records": state["round_records"],
                }
                (exchange_dir / "v2_results.json").write_text(
                    json.dumps(summary, indent=2), encoding="utf-8"
                )
                print(
                    f"[V2-OCH] ALL {preset.num_rounds} ROUNDS COMPLETE! "
                    f"final_val_loss={orch.best_loss:.4f} | accepted={accepted_cnt}/{preset.num_rounds} | "
                    f"wall={wall_sec:.1f}s | saved to {exchange_dir / 'v2_results.json'}",
                    flush=True,
                )
            else:
                state["current_round"] += 1

            return {
                "status": "round_complete",
                "round_idx": round_idx,
                "aggregated": True,
                "decision": decision,
                "done": state["done"],
            }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V2 FastAPI Orchestrator on Mac M3.")
    parser.add_argument("--preset", default="local_poc", choices=["local_poc", "kaggle_t4"])
    parser.add_argument("--rounds", type=int, default=None, help="Override num_rounds for quick V2 test.")
    parser.add_argument("--local-steps", type=int, default=None, help="Override local_steps_k.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", required=True, help="Shared bearer token for worker authentication.")
    args = parser.parse_args()

    preset = get_preset(args.preset)
    if args.rounds is not None:
        preset = replace(preset, num_rounds=args.rounds)
    if args.local_steps is not None:
        preset = replace(preset, local_steps_k=args.local_steps)

    app = create_app(preset=preset, token=args.token)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

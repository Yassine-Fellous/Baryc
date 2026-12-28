"""V2 Remote Decentralized Worker: connects over HTTPS to Mac M3 orchestrator and trains on local GPU."""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import httpx
import torch

from config import get_preset
from worker import run_worker_round


def _pick_worker_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _request_with_retry(fn, retries: int = 6, base_sleep: float = 2.0):
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            resp = fn()
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            wait = min(base_sleep * attempt, 15.0)
            print(f"[remote_worker] HTTP attempt {attempt}/{retries} failed ({exc}); retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"HTTP request failed after {retries} retries: {last_exc}")


def run_remote_worker(
    orchestrator_url: str,
    token: str,
    worker_id: int,
    work_dir: Path,
) -> None:
    base_url = orchestrator_url.rstrip("/")
    headers = {"X-Worker-Token": token}
    work_dir.mkdir(parents=True, exist_ok=True)

    device = _pick_worker_device()
    dev_label = (
        f"cuda:{torch.cuda.get_device_name(0)}"
        if device.type == "cuda"
        else str(device)
    )
    print(f"[remote_worker {worker_id}] Starting on device={dev_label} -> {base_url}", flush=True)

    with httpx.Client(timeout=httpx.Timeout(180.0, connect=30.0)) as client:
        # 1. Fetch orchestrator configuration
        status = _request_with_retry(lambda: client.get(f"{base_url}/status", headers=headers)).json()
        preset = get_preset(status["preset"])
        preset = replace(
            preset,
            num_rounds=int(status["target_rounds"]),
            local_steps_k=int(status["local_steps_k"]),
        )
        print(
            f"[remote_worker {worker_id}] Synced config: preset={preset.name}, "
            f"rounds={preset.num_rounds}, K={preset.local_steps_k}, init_best_loss={status['best_loss']:.4f}",
            flush=True,
        )

        # 2. Download public data partition once (worker NEVER sees secret_val.bin)
        part_path = work_dir / f"train_part{worker_id}.bin"
        if not part_path.exists():
            t_dl = time.perf_counter()
            resp = _request_with_retry(
                lambda: client.get(f"{base_url}/data/part/{worker_id}", headers=headers)
            )
            part_path.write_bytes(resp.content)
            print(
                f"[remote_worker {worker_id}] Downloaded {part_path.name} "
                f"({len(resp.content):,} bytes in {time.perf_counter() - t_dl:.2f}s)",
                flush=True,
            )

        # 3. Decentralized training loop across rounds
        while True:
            status = _request_with_retry(lambda: client.get(f"{base_url}/status", headers=headers)).json()
            if status["done"]:
                print(
                    f"[remote_worker {worker_id}] Training complete! Final orchestrator best_loss={status['best_loss']:.4f}",
                    flush=True,
                )
                break

            cur_round = int(status["current_round"])
            if worker_id in status["received_workers"]:
                print(
                    f"[remote_worker {worker_id}] Waiting for peer worker / orchestrator on round {cur_round}...",
                    flush=True,
                )
                time.sleep(2.5)
                continue

            # Download latest global weights W_t
            global_path = work_dir / f"global_round_{cur_round}.safetensors"
            t_w = time.perf_counter()
            w_resp = _request_with_retry(
                lambda: client.get(f"{base_url}/weights/global", headers=headers)
            )
            global_path.write_bytes(w_resp.content)
            dl_sec = time.perf_counter() - t_w

            # Run K local SGD steps on local GPU
            local_out = work_dir / f"update_w{worker_id}_r{cur_round}.safetensors"
            stats = run_worker_round(
                worker_id=worker_id,
                partition_path=part_path,
                global_weights_path=global_path,
                output_weights_path=local_out,
                round_idx=cur_round,
                preset=preset,
                device=device,
            )

            # Upload updated .safetensors to Mac M3 orchestrator
            t_up = time.perf_counter()
            payload_bytes = local_out.read_bytes()

            def _post_update():
                return client.post(
                    f"{base_url}/weights/submit/{worker_id}",
                    headers=headers,
                    params={
                        "round_idx": cur_round,
                        "tokens_seen": stats["tokens_seen"],
                        "mean_train_loss": stats["mean_train_loss"],
                        "elapsed_sec": stats["elapsed_sec"],
                        "worker_device": dev_label,
                    },
                    files={"file": (local_out.name, payload_bytes, "application/octet-stream")},
                )

            submit_resp = _request_with_retry(_post_update).json()
            up_sec = time.perf_counter() - t_up

            print(
                f"[remote_worker {worker_id}] Round {cur_round}/{preset.num_rounds} done | "
                f"train_loss={stats['mean_train_loss']:.4f} | "
                f"dl={dl_sec:.2f}s train={stats['elapsed_sec']:.2f}s up={up_sec:.2f}s | "
                f"orch={submit_resp.get('status')}",
                flush=True,
            )
            if submit_resp.get("done"):
                print(f"[remote_worker {worker_id}] Orchestrator signaled completion.", flush=True)
                break


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V2 remote worker connecting to Mac M3 orchestrator.")
    parser.add_argument("--orchestrator-url", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--worker-id", type=int, required=True, choices=[1, 2])
    parser.add_argument("--work-dir", type=Path, default=Path("./worker_cache"))
    args = parser.parse_args()

    run_remote_worker(
        orchestrator_url=args.orchestrator_url,
        token=args.token,
        worker_id=args.worker_id,
        work_dir=args.work_dir,
    )


if __name__ == "__main__":
    main()

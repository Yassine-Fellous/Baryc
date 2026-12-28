"""Build self-contained Kaggle T4 worker kernels (strictly excludes orchestrator & secret_val)."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KAGGLE_DIR = Path(__file__).resolve().parent

# Notice: orchestrator.py and secret_val.bin are NEVER packaged into worker kernels.
WORKER_SOURCE_FILES = [
    "vendor/minimind/model/__init__.py",
    "vendor/minimind/model/model_minimind.py",
    "config.py",
    "prepare_data.py",
    "poc_model.py",
    "worker.py",
    "remote_worker.py",
]


def build_worker_kernel(
    username: str,
    worker_id: int,
    orchestrator_url: str,
    token: str,
    enable_gpu: bool = False,
) -> Path:
    out_dir = KAGGLE_DIR / f"worker_{worker_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, str] = {}
    for rel_path in WORKER_SOURCE_FILES:
        raw = (PROJECT_ROOT / rel_path).read_bytes()
        payload[rel_path] = base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii")

    encoded_json = json.dumps(payload, indent=2)

    script = f'''"""Auto-generated Kaggle T4 remote worker #{worker_id} for MiniMind V2 decentralized training."""

from __future__ import annotations

import base64
import gzip
import os
import shutil
import subprocess
import sys
from pathlib import Path

BUNDLE: dict[str, str] = {encoded_json}
ORCHESTRATOR_URL = {orchestrator_url!r}
WORKER_TOKEN = {token!r}
WORKER_ID = {worker_id}


def main() -> None:
    work_dir = Path("/kaggle/working")
    project_dir = work_dir / f"minimind-worker-{{WORKER_ID}}"
    project_dir.mkdir(parents=True, exist_ok=True)

    if shutil.which("nvidia-smi"):
        subprocess.run(["nvidia-smi"], check=False)

    for pkg in ("safetensors", "transformers", "httpx"):
        try:
            __import__(pkg)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

    for rel_path, b64_data in BUNDLE.items():
        dest = project_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(gzip.decompress(base64.b64decode(b64_data)))

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        sys.executable,
        "-u",
        str(project_dir / "remote_worker.py"),
        "--orchestrator-url",
        ORCHESTRATOR_URL,
        "--token",
        WORKER_TOKEN,
        "--worker-id",
        str(WORKER_ID),
        "--work-dir",
        str(work_dir / f"cache_w{{WORKER_ID}}"),
    ]
    print(f"[kaggle_worker_{{WORKER_ID}}] Launching remote worker -> {{ORCHESTRATOR_URL}}", flush=True)
    proc = subprocess.run(cmd, cwd=str(project_dir), env=env)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
'''
    code_path = out_dir / "kaggle_remote_worker.py"
    code_path.write_text(script, encoding="utf-8")

    metadata = {
        "id": f"{username}/minimind-worker-{worker_id}",
        "title": f"MiniMind Worker {worker_id}",
        "code_file": "kaggle_remote_worker.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": enable_gpu,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[build_kaggle_worker] Built Kaggle worker {worker_id} in {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Kaggle worker kernel bundles.")
    parser.add_argument("--username", default="yassinefellous")
    parser.add_argument("--orchestrator-url", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--gpu", action="store_true", help="Request Kaggle GPU T4 for workers.")
    args = parser.parse_args()

    for wid in (1, 2):
        build_worker_kernel(args.username, wid, args.orchestrator_url, args.token, enable_gpu=args.gpu)


if __name__ == "__main__":
    main()

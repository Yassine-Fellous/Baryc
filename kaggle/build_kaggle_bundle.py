"""Package the modular minimind-poc source files into a single self-extracting Kaggle script."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KAGGLE_DIR = Path(__file__).resolve().parent
OUTPUT_SCRIPT = KAGGLE_DIR / "kaggle_run_poc.py"

SOURCE_FILES = [
    "vendor/minimind/model/__init__.py",
    "vendor/minimind/model/model_minimind.py",
    "config.py",
    "prepare_data.py",
    "poc_model.py",
    "orchestrator.py",
    "worker.py",
    "baseline.py",
    "run_poc.py",
]


def build_bundle() -> Path:
    payload: dict[str, str] = {}
    for rel_path in SOURCE_FILES:
        abs_path = PROJECT_ROOT / rel_path
        if not abs_path.exists():
            raise FileNotFoundError(f"Missing required source file: {abs_path}")
        raw = abs_path.read_bytes()
        payload[rel_path] = base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii")

    encoded_json = json.dumps(payload, indent=2)

    script = f'''"""Auto-generated self-extracting Kaggle launcher for MiniMind 64M T4 benchmark."""

from __future__ import annotations

import base64
import gzip
import os
import shutil
import subprocess
import sys
from pathlib import Path

BUNDLE: dict[str, str] = {encoded_json}


def main() -> None:
    work_dir = Path("/kaggle/working")
    project_dir = work_dir / "minimind-poc"
    project_dir.mkdir(parents=True, exist_ok=True)

    print("=== Kaggle Environment Check ===", flush=True)
    if shutil.which("nvidia-smi"):
        subprocess.run(["nvidia-smi"], check=False)
    else:
        print("nvidia-smi not found in PATH", flush=True)

    import torch
    print(f"Python: {{sys.version}}", flush=True)
    print(f"PyTorch: {{torch.__version__}} | CUDA available: {{torch.cuda.is_available()}}", flush=True)
    if torch.cuda.is_available():
        print(
            f"GPU: {{torch.cuda.get_device_name(0)}} | "
            f"Capability: {{torch.cuda.get_device_capability(0)}} | "
            f"Count: {{torch.cuda.device_count()}}",
            flush=True,
        )

    for pkg in ("safetensors", "transformers"):
        try:
            __import__(pkg)
        except ImportError:
            print(f"Installing missing package: {{pkg}}", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

    # Extract exact project files
    for rel_path, b64_data in BUNDLE.items():
        dest = project_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(gzip.decompress(base64.b64decode(b64_data)))
    print(f"Extracted {{len(BUNDLE)}} source files into {{project_dir}}", flush=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    log_path = work_dir / "benchmark_kaggle_t4.log"

    cmd = [sys.executable, "-u", str(project_dir / "run_poc.py"), "--preset", "kaggle_t4"]
    print(f"Running: {{' '.join(cmd)}}", flush=True)

    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=str(project_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
        ret = proc.wait()

    results_src = project_dir / "exchange" / "results.json"
    if results_src.exists():
        shutil.copy2(results_src, work_dir / "results_kaggle_t4.json")
        print(f"Copied results to {{work_dir / 'results_kaggle_t4.json'}}", flush=True)

    if ret != 0:
        raise SystemExit(ret)


if __name__ == "__main__":
    main()
'''
    OUTPUT_SCRIPT.write_text(script, encoding="utf-8")
    print(f"[build_kaggle_bundle] Wrote {OUTPUT_SCRIPT} ({OUTPUT_SCRIPT.stat().st_size:,} bytes)")
    return OUTPUT_SCRIPT


if __name__ == "__main__":
    build_bundle()

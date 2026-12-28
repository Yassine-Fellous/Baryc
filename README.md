# Baryc — Decentralized LLM Training with Local SGD, FedAvg & Private Statistical Validation

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Safetensors](https://img.shields.io/badge/Format-safetensors-2EA44F.svg)](https://github.com/huggingface/safetensors)
[![FastAPI](https://img.shields.io/badge/V2_Transport-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)

**Baryc** is a clean, modular, scientifically rigorous proof-of-concept for **decentralized language model pretraining** (**Data Parallelism / Local SGD + FedAvg**) with **private statistical validation** and **anti-poisoning gating**, benchmarked against an exact token-parity single-machine baseline.

It uses the real Dense **MiniMind** Transformer architecture (Qwen3-like: **RoPE**, **RMSNorm**, **QK-Norm**, **GQA**, **SwiGLU**, tied embeddings) — extracted cleanly into `vendor/minimind/model/` with zero external training frameworks (no DDP, no DeepSpeed, no MoE).

> **Headline Result (64.8M parameters on NVIDIA Tesla T4):**  
> Under a strictly identical budget of **4,096,000 tokens**, 2-worker Local SGD + FedAvg ($K=50$ local steps) achieves **`1.4448` validation loss** on the private `secret_val.bin` split vs **`1.4622`** for the single-machine baseline (**`-1.19%` better generalization**, `20/20` rounds accepted), while rejecting corrupted/Byzantine worker submissions (`75.00` vs `5.62` ref loss) with zero corruption of the global checkpoint.

---

## Architecture

Each remote compute node trains on its own public data partition (`train_part1.bin`, `train_part2.bin`) starting from the current global weights $W_t$, and returns only its updated trainable `.safetensors` weights. The **Orchestrator** (running locally on Apple Silicon M3) keeps `secret_val.bin` strictly private, aggregates worker updates via **FedAvg**, evaluates the candidate deterministically, and accepts the update **if and only if** `new_loss < best_loss`.

```mermaid
flowchart LR
    subgraph OCH["Orchestrator (Mac M3 — Private)"]
        W["Global Weights W_t (.safetensors)"]
        SEC["Private Validation Split (secret_val.bin)"]
        AGG["FedAvg Aggregation (float64, trainable params only)"]
        EVAL["Deterministic Evaluator (eval + no_grad + fixed batches)"]
        GATE{"new_loss < best_loss ?"}
        ACC["ACCEPT -> Update W_(t+1)"]
        REJ["REJECT -> Keep W_t intact"]
        AGG --> EVAL
        SEC --> EVAL
        EVAL --> GATE
        GATE -- Yes --> ACC
        GATE -- No --> REJ
        ACC -.-> W
    end

    subgraph WORKERS["Remote Compute Nodes (Kaggle / Cloud / Local)"]
        W1["Worker 1: Local MiniMind + train_part1.bin (K local steps)"]
        W2["Worker 2: Local MiniMind + train_part2.bin (K local steps)"]
    end

    W -- "1. Download W_t (.safetensors)" --> W1
    W -- "1. Download W_t (.safetensors)" --> W2
    W1 -- "2. Upload update_1.safetensors" --> AGG
    W2 -- "2. Upload update_2.safetensors" --> AGG
```

---

## Key Engineering & Scientific Guarantees

1. **Strict Token-Budget & Step Parity (`diff = 0` tokens):**
   - Distributed ($W$ workers, $R$ rounds, $K$ local steps, micro-batch $B_w$, sequence length $S$):
     $$T_{\text{distributed}} = R \cdot W \cdot K \cdot B_w \cdot S$$
   - Single-machine baseline (effective batch $B_b = W \cdot B_w$, steps $N = R \cdot K$, identical per-step sequences from `part1 ∪ part2` with zero boundary crossing):
     $$T_{\text{baseline}} = (R \cdot K) \cdot (W \cdot B_w) \cdot S = T_{\text{distributed}}$$
   - Verified programmatically by `assert` at the end of every run.
2. **Zero Data Leakage:**
   - UTF-8 byte-level tokenization (`vocab_size = 256`, no corpus-derived vocabulary).
   - TinyShakespeare (`1,115,394` bytes) is sliced into 3 strictly contiguous, disjoint binary files (`train_part1.bin` 45%, `train_part2.bin` 45%, `secret_val.bin` 10%) verified by SHA-256 and concatenation assertions.
   - Remote worker bundles (`kaggle/build_kaggle_worker.py`) **never package** `orchestrator.py` or `secret_val.bin`.
3. **Trainable-Only `.safetensors` Serialization & Tied-Weight Safety:**
   - Serializes and averages exclusively unique trainable parameters via `model.named_parameters()`, strictly excluding non-trainable RoPE buffers (`freqs_cos`, `freqs_sin`) and avoiding `safetensors` shared-memory errors on tied weights (`embed_tokens.weight` / `lm_head.weight`).
   - Atomic file writes (`tmp` + `os.replace`) and in-place tensor loading (`param.data.copy_`) preserve weight tying across rounds.
4. **Bitwise-Deterministic Validation & Automatic Cheater Rejection:**
   - Orchestrator evaluates on fixed non-overlapping batches of `secret_val.bin` (`model.eval()`, `torch.no_grad()`, `float32`) and asserts repeatability (`loss_a == loss_b`) before training starts.
   - Every benchmark includes an isolated **automatic cheater test** (`exchange/cheater_test/`) where a malicious worker injects Gaussian noise ($\sigma = 1.5$) into its weights; the orchestrator must reject the FedAvg candidate and keep the global checkpoint SHA-256 unchanged.

---

## Verified Benchmark Results

### 1. Scale Benchmark — 64.8M Dense MiniMind on NVIDIA Tesla T4 (`--preset kaggle_t4`)
- **Hardware:** Kaggle NVIDIA Tesla T4 (`Capability 7.5`, `PyTorch 2.11.0+cu130`, FP16 AMP)
- **Model:** `64,798,080` trainable params (`D=768, L=9, H_q=12, H_kv=4, head_dim=64, I=2432, S=256`)
- **Schedule:** $R=20$ rounds, $K=50$ local steps, $B_{\text{worker}}=8$, $B_{\text{baseline}}=16$, `lr=3e-4`, `seed=42`

| Metric | Baseline (1 machine) | Distributed (2W FedAvg) |
| :--- | :---: | :---: |
| Initial val loss (`model_v0`) | `5.6205` | `5.6205` |
| **Final val loss (`secret_val.bin`)** | `1.4622` *(best `1.4450` @ R18)* | **`1.4448`** |
| **Gap (Distributed − Baseline)** | — | **`-0.0174` (`-1.19%` better)** |
| Total tokens seen | `4,096,000` | `4,096,000` *(diff = 0)* |
| Wall-clock time (1 GPU sequential) | `274.19s` | `381.59s` |
| **Simulated 2× parallel wall-clock** | `274.19s` | **`206.00s`** *(**1.33× speedup**)* |
| Round acceptance rate | N/A | **`20/20` (`100.0%`)** |
| Cheater test (`W2` noise $\sigma=1.5$) | — | **REJECTED** (`75.0042` vs `5.6205`, checkpoint intact) |

> **Why did Distributed beat Baseline at 64.8M?**  
> Starting at round 18, the single-machine baseline began overfitting on `secret_val.bin` (`1.4450 → 1.4522 → 1.4622`), whereas FedAvg averaging across the two disjoint partitions acted as an implicit regularizer (similar to *Model Soups / SWA*), continuing to improve monotonically through round 20 (`1.4598 → 1.4511 → 1.4448`).

---

### 2. Local POC Benchmark — 1.62M Dense MiniMind on Apple M3 (`--preset local_poc`)
- **Hardware:** Apple M3 (`mps`, `float32`, full end-to-end run in **`87.40s`**)
- **Model:** `1,624,000` trainable params (`D=192, L=4, H_q=6, H_kv=2, head_dim=32, I=512, S=128`)
- **Schedule:** $R=12$ rounds, $K=25$ local steps, $B_{\text{worker}}=16$, $B_{\text{baseline}}=32$, `lr=1e-3`, `seed=42`

| Metric | Baseline (1 machine) | Distributed (2W FedAvg) |
| :--- | :---: | :---: |
| Initial val loss (`model_v0`) | `5.5445` | `5.5445` |
| **Final val loss (`secret_val.bin`)** | **`1.7518`** | `1.9100` (`+0.1582`) |
| Total tokens seen | `1,228,800` | `1,228,800` *(diff = 0)* |
| Wall-clock time (local sequential) | `36.40s` | `42.67s` |
| **Simulated 2× parallel wall-clock** | `36.40s` | **`25.59s`** *(**1.42× speedup**)* |
| Round acceptance rate | N/A | **`12/12` (`100.0%`)** |
| Cheater test (`W2` noise $\sigma=1.5$) | — | **REJECTED** (`39.3795` vs `5.5445`, checkpoint intact) |

---

### 3. V2 Live Cross-Internet Decentralized Run (Mac M3 ↔ 2 Remote Kaggle Nodes over HTTPS)
- **Setup:** `orchestrator_server.py` running live on **Mac M3 (`mps`)** with private `secret_val.bin` + HTTPS tunnel + bearer auth (`X-Worker-Token`), coordinating **2 independent remote Kaggle workers** (`minimind-worker-1` & `minimind-worker-2`) downloading/uploading `6.50 MB` `.safetensors` checkpoints over HTTPS (`local_poc`, $R=6$, $K=25$, `614,400` tokens).

| Round | Tokens Seen | V1 Local Val Loss | **V2 Live (Mac M3 ↔ Kaggle HTTPS)** | Gate |
| :---: | :---: | :---: | :---: | :---: |
| 0 | `0` | `5.5445` | **`5.5445`** | `INIT` |
| 1 | `102,400` | `2.8748` | **`2.8748`** | `ACCEPT` |
| 2 | `204,800` | `2.5254` | **`2.5254`** | `ACCEPT` |
| 3 | `307,200` | `2.3925` | **`2.3924`** | `ACCEPT` |
| 4 | `409,600` | `2.2804` | **`2.2803`** | `ACCEPT` |
| 5 | `512,000` | `2.1934` | **`2.1933`** | `ACCEPT` |
| 6 | `614,400` | **`2.1404`** | **`2.1404`** | `ACCEPT` |

Near bit-for-bit reproducibility across the internet (`2.1404` vs `2.1404`, `6/6` rounds accepted).

---

## Project Structure

```text
.
├── config.py                     # Presets (local_poc 1.62M, kaggle_t4 64.8M) & CUDA >= 7.0 guard
├── prepare_data.py               # TinyShakespeare download, UTF-8 byte tokenization, 3 disjoint splits
├── poc_model.py                  # Dense MiniMind wrapper & trainable-only atomic .safetensors I/O
├── baseline.py                   # Single-machine baseline with exact token & batch parity
├── worker.py                     # Stateless Local SGD worker (zero access to secret_val.bin)
├── orchestrator.py               # Deterministic evaluator, float64 FedAvg, gating & cheater test
├── run_poc.py                    # End-to-end V1 benchmark runner & comparison table
├── orchestrator_server.py        # V2 FastAPI orchestrator (runs on Mac, keeps secret_val private)
├── remote_worker.py              # V2 remote HTTP worker client (runs on Kaggle / RunPod / any GPU)
├── kaggle/
│   ├── kernel-metadata.json      # Kaggle T4 kernel metadata template
│   ├── build_kaggle_bundle.py    # Self-extracting bundler for Kaggle 64M T4 benchmark
│   └── build_kaggle_worker.py    # Self-extracting bundler for remote Kaggle workers (no secret data)
├── vendor/
│   └── minimind/
│       ├── LICENSE
│       └── model/
│           └── model_minimind.py # Vendored Dense MiniMind core (RoPE, RMSNorm, QK-Norm, GQA, SwiGLU)
└── requirements.txt
```

---

## Quickstart

### 1. Installation
```bash
git clone https://github.com/Yassine-Fellous/Baryc.git
cd Baryc
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the V1 Local Benchmark (Apple Silicon MPS / CPU, < 2 min)
```bash
python run_poc.py --preset local_poc
```
This automatically downloads TinyShakespeare, creates the 3 disjoint `.bin` splits, verifies deterministic evaluation, runs the single-machine baseline, executes the isolated cheater rejection test, runs the 2-worker FedAvg simulation, and prints the full comparison table.

### 3. Run the 64.8M Benchmark on Kaggle NVIDIA T4
```bash
python kaggle/build_kaggle_bundle.py
kaggle kernels push -p kaggle
```
*(Requires a configured Kaggle API token in `~/.kaggle/access_token` or `~/.kaggle/kaggle.json`.)*

### 4. Run V2 Live Decentralized Training (Mac Orchestrator ↔ Remote Workers)
1. **On your orchestrator machine (Mac M3):**
   ```bash
   python orchestrator_server.py --preset local_poc --rounds 6 --port 8765 --token YOUR_SECRET_TOKEN
   ```
2. **Expose it via an HTTPS tunnel** (e.g., Pinggy or Cloudflare Tunnel):
   ```bash
   ssh -p 443 -R0:127.0.0.1:8765 a.pinggy.io
   ```
3. **Launch remote workers** on any machine (Kaggle, RunPod, Colab, or another laptop):
   ```bash
   # Worker 1
   python remote_worker.py --orchestrator-url https://YOUR_TUNNEL_URL --token YOUR_SECRET_TOKEN --worker-id 1
   # Worker 2
   python remote_worker.py --orchestrator-url https://YOUR_TUNNEL_URL --token YOUR_SECRET_TOKEN --worker-id 2
   ```
   Or package & push directly to Kaggle nodes (`--gpu` for Tesla T4):
   ```bash
   python kaggle/build_kaggle_worker.py --username YOUR_KAGGLE_USER --orchestrator-url https://YOUR_TUNNEL_URL --token YOUR_SECRET_TOKEN --gpu
   kaggle kernels push -p kaggle/worker_1
   kaggle kernels push -p kaggle/worker_2
   ```

---

## Roadmap (V3)
- **DiLoCo Outer Optimizer:** apply Nesterov momentum on the orchestrator over pseudo-gradients $\Delta_i = W_t - W_{t,i}$ to support much larger local horizons ($K = 100\text{–}500$) with minimal bandwidth.
- **Byzantine-Resilient Individual Scoring:** evaluate each worker's update individually (or via Krum / Trimmed Mean) so honest contributions are still accepted even when a malicious worker participates in the same round.
- **Larger Corpora & Heterogeneous Fleets:** scale to FineWeb-Edu / TinyStories with MiniMind's native 6400-token BPE tokenizer across mixed Kaggle T4, RunPod, and Apple Silicon workers.

---

## Credits
Model architecture core (`vendor/minimind/model/model_minimind.py`) is vendored from [jingyaogong/minimind](https://github.com/jingyaogong/minimind) under its Apache-2.0 license.

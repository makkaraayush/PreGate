# PreGate: Predictive Lookahead Expert Offloading for Memory-Constrained MoE Inference

[![PyTorch 2.14+](https://img.shields.io/badge/PyTorch-2.14%2B-ee4c2c?style=flat-square)](https://pytorch.org/)
[![CUDA 13](https://img.shields.io/badge/CUDA-13.0-76b900?style=flat-square)](https://developer.nvidia.com/cuda-toolkit)
[![Architecture sm_120](https://img.shields.io/badge/Arch-Blackwell%20sm__120-0071c5?style=flat-square)](https://www.nvidia.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

**PreGate** eliminates the zero-lookahead stall in memory-constrained Mixture-of-Experts (MoE) inference by predicting downstream routing paths from early-layer hidden states and overlapping asynchronous host-to-device (H2D) PCIe DMA transfers behind active GPU compute. Across 4-way ablations on `allenai/OLMoE-1B-7B-0924` (16 layers, 64 experts per layer, top-8 active routing), PreGate decouples resident weight footprint from active decode stalls without modifying base model weights.

### Headline Telemetry (RTX 5080 16 GB + Ryzen 7 9800X3D, 4-Cycle Averages)

* **53.8% Peak VRAM Reduction (at `K=16`):** Reduces peak reserved VRAM from `13.91 GiB` (`14,242 MiB` Stock resident baseline) down to `6.43 GiB` (`6,582 MiB`), freeing `7.48 GiB` of GDDR7 headroom for KV caches (`5.30 GiB` reserved at `K=8`, a `61.9%` reduction; `6.69 GiB` max across the 105-prompt Instruct benchmark).
* **98.67% – 99.65% Async Prefetch DMA Overlap:** Masks scheduled H2D expert transfers on a dedicated CUDA `prefetch_stream` behind GPU compute — achieving `99.65%` overlap across `47,612` generated tokens in the 105-prompt Instruct evaluation (`424,474.2 ms` scheduled DMA vs. `1,490.54 ms` exposed wait) and `98.67%` (`2,109.95 ms` DMA vs. `28.04 ms` wait) in 4-cycle `K=16` Base ablation (`98.84%` on Instruct).
* **61.6% – 74.5% Exposed PCIe Stall Reduction:** Cuts exposed PCIe stall from `24.25 ms/tok` (Naive Sync) down to `9.30 ms/tok` at `K=16` and `6.18 ms/tok` at `K=24` on Base (`24.34 -> 10.09 -> 6.65 ms/tok` on Instruct).
* **85.30% Decode Cache Hit Rate (`90.77%` at `K=24`):** Layer 3 `ScoutNet` (`79.90 us` kernel) + conditional Layer 11 `DriftGuard` raise `L13-L15` deep-layer hit rates from `67.94%` (Static Popularity) and `81.52%` (`ScoutNet` alone) up to `84.58%` (`84.40%` on Instruct), with **`309/320` (`96.6%`)** greedy token parity on Instruct (`219/320` on Base).

---

## System Architecture: The Triple-AI Hybrid Rewire

![PreGate Systems Evaluation](assets/pregate_benchmark_results.png)

In standard `bfloat16` execution, `OLMoE-1B-7B` packs all 64 experts per layer into contiguous 3D parameter tensors (`gate_up_proj` and `down_proj`), consuming `14.41 GiB` reserved VRAM (`13.03 GiB` allocated) even before scaling KV cache budgets. Offloading experts on demand stalls the GPU at every layer boundary because router indices are resolved immediately before the expert matrix multiplies. PreGate replaces reactive demand paging with four coordinated components:

1. **Zero-Copy Streaming Loader and `PinnedExpertPool` (`scripts/03_async_engine.py`)**
   Instead of loading a full `14 GB` state dict into pageable CPU memory before eviction, `build_pregate_engine` initializes the model via `init_empty_weights()` and streams cold shards directly from `safetensors.safe_open` into GPU shared weights (Layers 0-3 + shared attention/norms/routers) and a page-locked DDR5 warehouse (`9.00 GiB` / `9.66 GB` across Layers 4-15). Each expert's `gate_up_proj` and `down_proj` weights are packed contiguously as `[64, 3072, 2048]` `bfloat16`, making every expert fetch a single contiguous `12 MiB` DMA transfer (`44.73 GB/s` pinned single-slice vs. `34.24 GB/s` pageable).

2. **`ScoutNet` Early-Layer Lookahead Predictor (`scripts/02_train_scout.py`)**
   Wired to Layer 3's residual output via a forward hook, `ScoutNet` (`1,447,168` parameters, `5.52 MB` in FP32) scores all 64 experts across Layers 4 through 15 in a single `79.90 us` pass:
   ```text
   Layer 3 Hidden State [B, 2048]
     -> LayerNorm(2048) -> Linear(2048, 512) -> GELU -> Dropout(0.15) -> Linear(512, 768)
     -> Reshape [B, 12, 64]  (independent multi-label logits via BCEWithLogitsLoss)
   ```
   Trained in `3.86s` on `10,164` harvested hidden-state/routing pairs across 62 multi-domain sequences (sequence-aware split: `8,860` train / `1,304` validation), `ScoutNet` achieves `80.42%` Recall@8, `91.46%` Recall@12, and `95.53%` Recall@16 (compared against `23.25%` / `32.42%` / `40.59%` for static frequency baselines).

   ![ScoutNet Training Metrics](assets/scout_training_metrics.png)

3. **Confidence-Gated `PreGateCoordinator` and Unified `VRAMExpertCache`**
   Each offloaded layer (`L4-L15`) maintains a fixed-size `LayerSlotCache` (`[K, 3072, 2048]`, `bfloat16`) with LRU eviction and Belady's MIN ascending order for prefill. Launching blindly for all `K` predicted experts causes severe cache thrashing when routing confidence is diffuse. `PreGateCoordinator` therefore filters `ScoutNet` probabilities with confidence gating (`PREFETCH_PROB_THRESH = 0.45`, capped at `min(K, PREFETCH_MAX_K)` with `PREFETCH_MAX_K = 8`) and dispatches non-blocking H2D transfers onto `prefetch_stream`, synchronized per layer through lightweight `torch.cuda.Event` markers.

4. **`DriftGuard` Deep-Layer Micro-Refiner (`Layer 11 -> L13-L15`)**
   Residual updates and attention mixing between Layer 4 and Layer 11 shift token representations, reducing `ScoutNet` Recall@12 in Layers 13-15 (`84.34%` offline validation on reference prompts; `81.52%` decode cache hit rate at `K=16`). `DriftGuard` (`577,984` parameters) inspects cosine similarity between Layer 3 and Layer 11 hidden states; whenever `cos_sim(h_3, h_11) < 0.3297` (calibrated validation median), it issues targeted corrective async prefetches for `L13-L15`. In offline validation on deep layers, `DriftGuard` lifts `R@12` from `84.34%` to `91.16%` (`92.18%` fused) and `R@16` from `90.72%` to `95.52%` (`96.41%` fused).

---

## Benchmark & Ablation Studies

All benchmarks were executed across **4 independent cycles** in isolated CUDA worker subprocesses (`scripts/04_benchmark.py --cycles 4`) over identical prompts (`320` generated tokens/cycle, re-seeded cache state before each cycle) on both `allenai/OLMoE-1B-7B-0924` (Base) and `allenai/OLMoE-1B-7B-0924-Instruct` (Instruct). Unmodified Stock resident execution provides the compute ceiling at `13.03 GiB` allocated / `13.91 GiB` reserved VRAM (`73.07 ± 0.78 tok/s` overall, `37.4 ± 4.1 ms` TTFT on Base; `71.58 ± 1.02 tok/s`, `38.0 ± 3.7 ms` TTFT on Instruct).

### PCIe Host-to-Device Bandwidth Probe

Measured directly between DDR5 system RAM and RTX 5080 GDDR7 over active PCIe Gen 5 x16:

| Transfer Size | Pageable Latency | Pageable Bandwidth | Pinned DDR5 Latency | Pinned DDR5 Bandwidth |
| :--- | ---: | ---: | ---: | ---: |
| `12 MiB` (1 expert slice) | `0.368 ms` | `34.16 GB/s` | `0.327 – 0.349 ms` | `36.03 – 38.44 GB/s` |
| `192 MiB` (16-expert burst) | `7.860 – 7.957 ms` | `25.30 – 25.61 GB/s` | `4.247 – 4.306 ms` | `46.75 – 47.41 GB/s` |

### Table 1A: Base Model (`OLMoE-1B-7B-0924`) — Stock vs. 4-Way Ablation (`K = 16`, 4 Cycles)

| Configuration | Peak VRAM (GiB) | TTFT (ms) | Decode Hit (%) | L13-15 Hit (%) | Exposed Stall (ms/tok) | Decode Speed (tok/s) | Overall Speed (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock OLMoE (Resident VRAM)* | 13.91 | 37.4 ± 4.1 | 100% resident | 100% resident | 0.00 | 75.14 ± 0.47 | 73.07 ± 0.78 |
| Naive Sync Offload | 6.43 | 270.6 ± 5.3 | 0.00% | 0.00% | 24.25 | 28.16 ± 0.13 | 25.48 ± 0.19 |
| Static Popularity Cache | 6.43 | 229.0 ± 5.7 | 67.40% | 67.94% | 9.11 | 42.02 ± 0.52 | 36.95 ± 0.59 |
| PreGate (ScoutNet Only) | 6.43 | 235.8 ± 3.3 | 84.54% | 81.52% | 9.47 | 37.06 ± 0.24 | 33.01 ± 0.25 |
| PreGate (Full Triple-AI) | 6.43 | 235.3 ± 2.9 | 85.30% | 84.58% | 9.30 | 36.42 ± 0.27 | 32.51 ± 0.27 |

*\*Reference compute ceiling with all 64 experts per layer resident in VRAM (load time `7.20s`, `320/320` reference tokens). All offloaded Base runs at `K=16` match `219/320` (`68.4%`) greedy Stock tokens (`grouped_mm` vs. eager accumulation).*

### Table 1B: Instruct Model (`OLMoE-1B-7B-0924-Instruct`) — Stock vs. 4-Way Ablation (`K = 16`, 4 Cycles)

![PreGate Instruct Systems Evaluation](assets/pregate_benchmark_results_instruct.png)

| Configuration | Peak VRAM (GiB) | TTFT (ms) | Decode Hit (%) | L13-15 Hit (%) | Exposed Stall (ms/tok) | Decode Speed (tok/s) | Overall Speed (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock OLMoE-Instruct (Resident)* | 13.91 | 38.0 ± 3.7 | 100% resident | 100% resident | 0.00 | 73.60 ± 1.04 | 71.58 ± 1.02 |
| Naive Sync Offload | 6.43 | 279.9 ± 3.5 | 0.00% | 0.00% | 24.34 | 27.85 ± 0.25 | 25.15 ± 0.24 |
| Static Popularity Cache | 6.43 | 230.7 ± 4.7 | 61.75% | 62.63% | 10.37 | 40.96 ± 0.28 | 36.14 ± 0.32 |
| PreGate (ScoutNet Only) | 6.43 | 238.1 ± 1.3 | 84.27% | 80.70% | 10.15 | 35.84 ± 0.23 | 32.01 ± 0.22 |
| PreGate (Full Triple-AI) | 6.43 | 239.0 ± 3.6 | 85.20% | 84.40% | 10.09 | 35.23 ± 0.32 | 31.52 ± 0.32 |

*Greedy Stock token parity on Instruct: **`309/320` (`96.6%`)** across all offloaded configs (`12.79s` load time vs. `5.79s` Stock).*

*Key Systems Finding:* Lookahead prefetching consistently improves cache hit rates (`+17.90` percentage points on Base and `+23.45` percentage points on Instruct over Static Popularity overall; `+3.06` and `+3.70` points in `L13-L15` from `DriftGuard` over `ScoutNet` alone), while hiding `98.67%–98.84%` of scheduled async prefetch wait time (`28.04–28.52 ms` wait vs. `2,109.95–2,469.02 ms` async DMA). However, on a single-H2D-copy-engine GeForce GPU over PCIe Gen 5 x16, concurrent speculative prefetches contend with foreground cache-miss copies on the same hardware copy engine (`2,901 ms` exposed miss DMA for PreGate's `~4,445` misses vs. `2,869 ms` for Static Popularity's `~9,858` uncontended misses on Base), and Python/WDDM host-sync calls (`top_k.cpu()`, `cos_sim.item()`, per-layer `tolist()`) allow `Static Popularity Cache` (`36.95` Base / `36.14 tok/s` Instruct) to retain an end-to-end throughput edge over `Full Triple-AI` (`32.51` / `31.52 tok/s`) at `K=16`.

### Table 2: VRAM-Throughput Pareto Sweep (`Full Triple-AI`, 4 Cycles)

| Model | K Slots | VRAM Alloc (GiB) | VRAM Reserved (GiB) | TTFT (ms) | Decode Hit (%) | L13-15 Hit (%) | PCIe Stall (ms/tok) | Overall Speed (tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 8 | 5.16 | 5.30 | 264.0 ± 3.4 | 69.76% | 68.21% | 16.59 | 27.37 ± 0.20 |
| Base | 12 | 5.72 | 5.87 | 248.7 ± 2.9 | 80.21% | 78.97% | 11.88 | 30.39 ± 0.14 |
| Base | 16 | 6.28 | 6.43 | 235.3 ± 2.9 | 85.30% | 84.58% | 9.30 | 32.51 ± 0.27 |
| Base | 24 | 7.41 | 7.55 | 212.6 ± 2.9 | 90.77% | 90.50% | 6.18 | 35.91 ± 0.31 |
| Instruct | 8 | 5.16 | 5.30 | 269.7 ± 1.2 | 72.09% | 70.37% | 16.53 | 26.73 ± 0.16 |
| Instruct | 12 | 5.72 | 5.87 | 253.4 ± 2.5 | 81.12% | 80.22% | 12.72 | 29.39 ± 0.20 |
| Instruct | 16 | 6.28 | 6.43 | 239.0 ± 3.6 | 85.20% | 84.40% | 10.09 | 31.52 ± 0.32 |
| Instruct | 24 | 7.41 | 7.55 | 212.7 ± 1.4 | 90.03% | 89.54% | 6.65 | 34.89 ± 0.17 |

### Table 3: 105-Prompt Multi-Domain Instruct Evaluation (`OLMoE-1B-7B-0924-Instruct`, `K = 16`)

Across 105 standalone prompts spanning 10 domains (`47,612` total tokens generated via [`scripts/07_eval_105.py`](scripts/07_eval_105.py); full breakdown in [`results/eval_105_report.md`](results/eval_105_report.md)), PreGate completes every generation with `0` runtime anomalies (`empty_reply`, `whitespace_flood`, `role_leak`, `line_repeat_loop`, or `hit_max_tokens`):

| Metric | Value | Notes |
| :--- | ---: | :--- |
| Prompts / Generated Tokens | `105 / 47,612` | `1,662.4s` total wall time (`1,660.27s` active decode) |
| Mean Decode Throughput | `28.68 tok/s` | Peak domain throughput `31.20 tok/s` (Mathematics) |
| Mean Decode Cache Hit Rate (`L4-L15`) | `84.02%` | Domain range `81.09%` (Law) to `87.35%` (Mathematics) |
| Mean Deep-Layer Hit Rate (`L13-L15`) | `81.72%` | Domain range `77.91%` to `85.94%` |
| Aggregate Async Prefetch DMA Overlap | `99.65%` | `424,474.2 ms` scheduled DMA vs. `1,490.54 ms` exposed wait (`99.44%–99.76%` per prompt) |
| Max Peak Reserved VRAM | `6.69 GiB` | Mean `6.61 GiB` across long multi-turn contexts |

---

## Future Applications & Scaling Roadmap

1. **Eliminating WDDM Host Round-Trips via Device-Side Cache Indexing:** Moving LRU lookup, hit bitmasks, and confidence-threshold selection into custom Triton/CUDA kernels or CUDA Graphs removes the `top_k.cpu()` and `cos_sim.item()` host synchronizations, unlocking the full latency advantage of `85-91%` cache hit rates even on PCIe Gen 5 links.
2. **70B-120B Consumer Serving on 16-24 GB GPUs:** With expert weights residing primarily in pinned DDR5 (`64-128 GB`) and a bounded `K`-slot hot cache in VRAM, lookahead routing predictability allows large sparse MoE models (e.g., Mixtral-8x22B or Qwen-MoE variants) to serve interactively on workstation hardware where resident execution is physically impossible.
3. **HBM-to-CXL and Three-Tier NVMe Offloading:** Extending `PinnedExpertPool` across NUMA-local CXL 3.0 memory expanders and `io_uring`/GPUDirect Storage NVMe backing tiers pairs naturally with layer-wise lookahead windows, especially over slower PCIe Gen 3/4 risers or networked interconnects where each saved miss eliminates `0.5-1.5 ms` per expert slice.
4. **Joint Speculative Decoding and Batch Prefetching:** Running speculative draft verification batches of `4-8` tokens enables amortized single-DMA prefetches over shared hot experts across adjacent verification positions.

---

## Honest Engineering Limitations

* **Verified Hardware Testbed & PCIe Contention Disclosure:** All benchmarks were captured on an **NVIDIA GeForce RTX 5080** (`16303 MiB`, Blackwell `sm_120`, CUDA 13.5 UMD), **AMD Ryzen 7 9800X3D**, and **32 GiB (`2 x 16 GiB`) G.SKILL DDR5-6000** connected via native **PCIe Gen 5 x16** (`pcie_gen_current=5`, `pcie_gen_max=5`, `pcie_width=16`, measuring `46.75–47.41 GB/s` pinned burst). Because consumer GeForce GPUs expose a single hardware H2D Copy Engine and Windows WDDM requires CPU-GPU synchronization (`top_k.cpu()`, `cos_sim.item()`, per-layer `.tolist()`), speculative `prefetch_stream` transfers contend with unpredicted synchronous misses, causing `Static Popularity Cache` (`36.95` Base / `36.14 tok/s` Instruct) to outperform `Full Triple-AI` (`32.51` / `31.52 tok/s`) at `K=16` on PCIe Gen 5 despite `17.9–23.5%` lower cache hit rates.
* **Prefill / TTFT Overhead (`~6.3x` vs. Stock):** Multi-token prompt prefills touch broad expert subsets (`30.0–30.2%` prefill hit rate at `K=16`), increasing Time-To-First-Token from `37.4–38.0 ms` (Stock resident) to `235.3–239.0 ms` (`212.6–212.7 ms` at `K=24`).
* **Kernel Accumulation Precision (`grouped_mm` vs. `F.linear`):** `transformers 5.24.1` defaults `OLMoE` to CUTLASS `grouped_mm` on Blackwell, whereas `PreGateExpertsModule` executes `F.linear` + `index_add_` (matching OLMoE's eager implementation) to avoid empty-bin `grouped_mm` overhead during single-token `S=8` cache lookups. Even on unmodified resident `OLMoE`, `eager` vs. `grouped_mm` agrees on `170/320` Base tokens due to 1-ULP `bfloat16` rounding on narrow logit margins. Across 4-cycle evaluation, PreGate matches `219/320` (`68.4%`) greedy Base tokens and `309/320` (`96.6%`) greedy Instruct tokens against the unmodified Stock baseline.
* **Host Commit Constraints on 32 GB Systems:** Pinning `9.00 GiB` of expert weights via `cuMemHostAlloc` alongside WDDM VRAM mirror allocations places process Private Commit around `21.7–24.2 GiB` (`~14 GiB` RSS); `scripts/03_async_engine.py` uses `init_empty_weights()` + `safetensors.safe_open` zero-copy streaming plus automatic per-layer pageable DDR5 fallback if host pinned quota tightens.

---

## Reproducibility & Quickstart

### 1. Environment Setup

Requires Python 3.11+, an NVIDIA GPU with CUDA 13 (`torch>=2.14.0` for Blackwell `sm_120`), and sufficient RAM to pin `9.00 GiB` (`32 GiB` DDR5 recommended).

```bash
git clone https://github.com/makkaraayush/PreGate.git
cd PreGate

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux: source venv/bin/activate

# Install PyTorch CUDA 13 wheel + dependencies:
pip install --pre torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

### 2. Four-Stage Execution Pipeline

```bash
# Stage 1: Inspect OLMoE module shapes and harvest Layer 3 states + L4-L15 routing labels (~19s)
python scripts/01_inspect_and_harvest.py

# Stage 2: Train ScoutNet on harvested routing traces & plot training curves (~4s)
python scripts/02_train_scout.py

# Stage 3: Calibrate DriftGuard at Layer 11 and verify zero-copy streaming async engine
python scripts/03_async_engine.py          # pass --recalibrate to force DriftGuard retraining

# Stage 4: Run PCIe bandwidth probe, 4-way ablation (K=16), and Pareto sweep (K=8..24)
python scripts/04_benchmark.py             # pass --plot-only to regenerate plots from results/benchmark_results.json

# Stage 5: Launch interactive chat with live VRAM/RAM/expert telemetry or compare vs. regular OLMoE
python scripts/05_chat.py --model auto --k 16
python scripts/05_chat.py --compare --k 16 --prompt "Explain asynchronous CUDA streams:"

# Stage 6: Launch local Web UI (streaming chat, model switcher, live telemetry, and comparison)
python scripts/06_ui.py --model auto --port 7860 --k 16
# Or double-click launch_ui.bat on Windows (optional arg: launch_ui.bat 24)

# Stage 7: Run 105-prompt multi-domain Instruct routing & telemetry benchmark
python scripts/07_eval_105.py --k 16
```

### Repository Structure

```text
PreGate/
├── scripts/
│   ├── 01_inspect_and_harvest.py
│   ├── 02_train_scout.py
│   ├── 03_async_engine.py
│   ├── 04_benchmark.py
│   ├── 05_chat.py
│   ├── 06_ui.py
│   └── 07_eval_105.py
├── results/
│   ├── benchmark_results.json
│   ├── benchmark_results_instruct.json
│   ├── eval_105_report.md
│   └── eval_105_results.json
├── assets/
│   ├── pregate_benchmark_results.png
│   ├── pregate_benchmark_results_instruct.png
│   ├── scout_training_metrics.png
│   └── scout_training_metrics_instruct.png
├── checkpoints/                          # gitignored (*.pt)
├── .gitignore
├── launch_ui.bat
├── LICENSE
├── README.md
└── requirements.txt
```

| File | Description |
| :--- | :--- |
| `scripts/01_inspect_and_harvest.py` | Hooks `OLMoE-1B-7B-0924` Layer 3 hidden states and Layers 4-15 top-8 router decisions into `checkpoints/scout_dataset.pt`. |
| `scripts/02_train_scout.py` | Trains 2-layer `ScoutNet` (`BCEWithLogitsLoss`, sequence-aware split) and renders `assets/scout_training_metrics.png`. |
| `scripts/03_async_engine.py` | Zero-copy `safetensors` streaming loader, `PinnedExpertPool`, `VRAMExpertCache`, `PreGateCoordinator`, and `DriftGuard` calibration. |
| `scripts/04_benchmark.py` | Subprocess-isolated PCIe bandwidth probe, 4-way architectural ablation (`K=16`), and Pareto frontier sweep (`K=8..24`). |
| `scripts/05_chat.py` | Interactive streaming chat CLI with live VRAM/RAM/expert telemetry and Regular-vs-PreGate `--compare` runner. |
| `scripts/06_ui.py` | Local Web UI (`http://127.0.0.1:7860`) with SSE chat streaming, live memory/cache/expert sidebar, and side-by-side comparator. |
| `scripts/07_eval_105.py` | 105-prompt multi-domain Instruct benchmark measuring throughput, cache hit rates, async DMA overlap, anomaly checks, and domain routing cosine similarity. |
| `launch_ui.bat` | One-click Windows launcher that opens `http://127.0.0.1:7860` and starts `scripts/06_ui.py`. |
| `results/benchmark_results.json` | Raw 4-cycle machine-readable Stage 4 benchmark telemetry (`OLMoE-1B-7B-0924` Base). |
| `results/benchmark_results_instruct.json` | Raw 4-cycle machine-readable Stage 4 benchmark telemetry (`OLMoE-1B-7B-0924-Instruct`). |
| `results/eval_105_report.md` | Per-domain performance, cosine similarity, and audit findings from the 105-prompt Instruct benchmark (Table 3). |
| `results/eval_105_results.json` | Raw machine-readable telemetry and outputs for all 105 Instruct prompts. |
| `assets/pregate_benchmark_results.png` | 2x2 MLSys summary figure for Base (`4` cycles, `mean ± std`). |
| `assets/pregate_benchmark_results_instruct.png` | 2x2 MLSys summary figure for Instruct (`4` cycles, `mean ± std`). |
| `assets/scout_training_metrics.png` | Stage 2 `ScoutNet` convergence, Recall@K evaluation, and per-layer decay curves (Base). |
| `assets/scout_training_metrics_instruct.png` | Stage 2 `ScoutNet` convergence, Recall@K evaluation, and per-layer decay curves (Instruct). |
| `requirements.txt` | Python package dependencies. |

---

## License

Released under the [MIT License](LICENSE).

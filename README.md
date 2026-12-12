# PreGate: Predictive Lookahead Expert Offloading for Memory-Constrained MoE Inference

[![PyTorch 2.14+](https://img.shields.io/badge/PyTorch-2.14%2B-ee4c2c?style=flat-square)](https://pytorch.org/)
[![CUDA 13](https://img.shields.io/badge/CUDA-13.0-76b900?style=flat-square)](https://developer.nvidia.com/cuda-toolkit)
[![Architecture sm_120](https://img.shields.io/badge/Arch-Blackwell%20sm__120-0071c5?style=flat-square)](https://www.nvidia.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

**PreGate** eliminates the zero-lookahead stall in memory-constrained Mixture-of-Experts (MoE) inference by predicting downstream routing paths from early-layer hidden states and overlapping asynchronous host-to-device (H2D) PCIe DMA transfers behind active GPU compute. Across 4-way ablations on `allenai/OLMoE-1B-7B-0924` (16 layers, 64 experts per layer, top-8 active routing), PreGate decouples resident weight footprint from active decode stalls without modifying base model weights.

### Headline Telemetry (RTX 5080 16 GB + Ryzen 7 9800X3D)

* **55.4% Peak VRAM Reduction (at `K=16`):** Reduces peak reserved VRAM from `14.41 GiB` (`14,754 MiB`) down to `6.43 GiB` (`6,582 MiB`), freeing `7.98 GiB` of GDDR7 headroom for KV caches (`5.30 GiB` reserved at `K=8`, a `63.2%` reduction; `6.69 GiB` max across the 105-prompt Instruct benchmark).
* **98.53% – 99.65% Async Prefetch DMA Overlap:** Masks scheduled H2D expert transfers on a dedicated CUDA `prefetch_stream` behind GPU compute — achieving `99.65%` overlap across `47,612` generated tokens in the 105-prompt Instruct evaluation (`424,474.2 ms` scheduled DMA vs. only `1,490.54 ms` exposed `wait_event` stall; matching live UI telemetry) and `98.53%` (`2,114.02 ms` DMA vs. `31.09 ms` wait) across the short `320`-token Stage 4 `K=16` base-model ablation (`99.08%` at `K=8`).
* **68.9% Exposed PCIe Stall Reduction:** Cuts total exposed PCIe stall from `24.34 ms/tok` under synchronous on-demand offloading down to `7.56 ms/tok` at `K=16` (`5.59 ms/tok` at `K=24`).
* **85.30% Decode Cache Hit Rate (`90.77%` at `K=24`):** Layer 3 `ScoutNet` (`79.90 us` CUDA kernel latency) plus conditional Layer 11 `DriftGuard` recovery raise end-to-end `L13-L15` deep-layer hit rates from `67.94%` (static popularity cache) and `81.52%` (`ScoutNet` alone) up to `84.58%`.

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

All benchmarks were executed in isolated worker subprocesses (`scripts/04_benchmark.py`) over identical prompts (`320` generated tokens, seeded cache state across `K`-slot sweeps) on a warmed `allenai/OLMoE-1B-7B-0924` instance. Unmodified resident execution serves as the compute ceiling at `13.03 GiB` allocated / `14.41 GiB` reserved VRAM (`58.66 tok/s`, `5.46 s` for 320 tokens).

### PCIe Host-to-Device Bandwidth Probe

Measured directly between DDR5 system RAM and RTX 5080 GDDR7 over the active PCIe interface:

| Transfer Size | Pageable Latency | Pageable Bandwidth | Pinned DDR5 Latency | Pinned DDR5 Bandwidth |
| :--- | ---: | ---: | ---: | ---: |
| `12 MiB` (1 expert slice) | `0.368 ms` | `34.24 GB/s` | `0.281 ms` | `44.73 GB/s` |
| `192 MiB` (16-expert burst) | `8.096 ms` | `24.87 GB/s` | `4.902 ms` | `41.07 GB/s` |

### Table 1: 4-Way Architectural Ablation (`K = 16` Slots/Layer) vs. Resident Baseline

| Configuration | Peak VRAM (GiB) | Overall Decode Hit Rate (%) | Deep Layer L13-L15 Hit Rate (%) | Async DMA Overlap (%) | Exposed PCIe Stall (ms/tok) | Throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unmodified OLMoE (Resident VRAM)* | 14.41 | N/A (100% resident) | N/A (100% resident) | N/A (no offload) | 0.00 | 58.66 |
| Naive Sync Offload | 6.43 | 0.00% | 0.00% | N/A (0% async) | 24.34 | 23.93 |
| Static Popularity Cache | 6.43 | 67.40% | 67.94% | N/A (0% async) | 9.15 | 30.02 |
| PreGate (ScoutNet Only) | 6.43 | 84.54% | 81.52% | 98.36% | 7.81 | 29.03 |
| PreGate (Full Triple-AI) | 6.43 | 85.30% | 84.58% | 98.53% | 7.56 | 28.71 |

*\*Reference compute ceiling with all 64 experts per layer resident in VRAM (no offloading).*

*Key Systems Finding:* Lookahead prefetching consistently improves cache hit rates (`+17.90` percentage points over `Static Popularity Cache` overall; `+3.06` percentage points in `L13-L15` from `DriftGuard` over `ScoutNet` alone) and drops exposed PCIe wire stalls from `24.34 ms/tok` (`Naive Sync`) and `9.15 ms/tok` (`Static Popularity`) down to `7.56 ms/tok` (of which only `31.09 ms` total / `0.097 ms/tok` is stream wait stall, hiding `98.53%` of scheduled H2D DMA in short 64-token bursts and `99.65%` over full multi-hundred-token generations, with the remainder from synchronous unpredicted cache misses). On this native PCIe Gen 5 x16 testbed (`44.73 GB/s` pinned), however, Python-level WDDM host-device synchronization (`top_k.cpu()` in `ScoutNet` and `cos_sim.item()` in `DriftGuard`) adds roughly `2-3 ms/tok` of host launch latency, allowing `Static Popularity Cache` (`30.02 tok/s`) to retain a narrow end-to-end throughput edge over `Full Triple-AI` (`28.71 tok/s`) at `K=16` while `PreGate` achieves lower wire stall (`7.56` vs. `9.15 ms/tok`).

### Table 2: VRAM-Throughput Pareto Sweep (`Full Triple-AI`)

| Cache Slots / Layer (K) | Peak VRAM Alloc (GiB) | Peak VRAM Reserved (GiB) | Overall Decode Hit Rate (%) | Deep Layer L13-L15 Hit Rate (%) | Async DMA Overlap (%) | Exposed PCIe Stall (ms/tok) | Throughput (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 5.16 | 5.30 | 69.76% | 68.21% | 99.08% | 13.44 | 24.80 |
| 12 | 5.72 | 5.87 | 80.21% | 78.97% | 98.78% | 10.14 | 27.30 |
| 16 | 6.28 | 6.43 | 85.30% | 84.58% | 98.53% | 7.56 | 28.71 |
| 24 | 7.41 | 7.55 | 90.77% | 90.50% | 98.05% | 5.59 | 33.66 |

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

* **Verified Hardware Testbed Disclosure:** All benchmarks were captured on an **NVIDIA GeForce RTX 5080** (`16303 MiB`, Blackwell `sm_120`, CUDA 13.5 UMD), **AMD Ryzen 7 9800X3D**, and **32 GiB (`2 x 16 GiB`) G.SKILL DDR5-6000** connected via native **PCIe Gen 5 x16** (`pcie_gen_current=5`, `pcie_gen_max=5`, `pcie_width=16`), NOT a PCIe 4.0 riser (`~24 GB/s` was observed only on `192 MiB` *pageable* host bursts; pinned DDR5 transfers reached `41.07-44.73 GB/s`). Consequently, on PCIe Gen 5 x16 under Windows WDDM, Python dispatch/sync overhead nearly cancels out the `1.59 ms/tok` wire-stall advantage over static caching; PreGate's wall-clock throughput win is expected to widen substantially on PCIe Gen 4/3 links or larger expert dimensions (`>12 MiB`/expert).
* **Prefill Batch-Size Sparsity Collapse:** When processing large prompt prefills (`B >= 8` tokens simultaneously), the union of top-8 expert indices rapidly approaches all 64 experts per layer. PreGate targets single-stream / small-batch autoregressive decode where per-token sparsity remains bounded.
* **Kernel Accumulation Precision (`grouped_mm` vs. `F.linear`):** `transformers 5.24.1` defaults `OLMoE` to CUTLASS `grouped_mm` on Blackwell, whereas `PreGateExpertsModule` executes `F.linear` + `index_add_` (matching OLMoE's eager implementation) to avoid empty-bin `grouped_mm` overhead during single-token `S=8` cache lookups. Even on unmodified resident `OLMoE`, `eager` vs. `grouped_mm` agrees on `170/320` greedy tokens due to 1-ULP `bfloat16` rounding on narrow logit margins. Across the standalone Stage 3 5-prompt verification (`320` tokens), PreGate produces exact layer matches against `eager` (`0.000000` max diff when kernels align) and matches `219/320` (`68.44%`) greedy tokens (`64/64` on Prompts 2 and 5, `60/64` on Prompt 3) against the `grouped_mm` baseline.
* **Host Commit Constraints on 32 GB Systems:** Pinning `9.00 GiB` of expert weights via `cuMemHostAlloc` requires avoiding transient `from_pretrained` full-model CPU staging on 32 GB Windows hosts (`commit_limit` exhaustion). Using `scripts/03_async_engine.py`'s `init_empty_weights()` + `safetensors.safe_open` zero-copy loader avoids this spike.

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
│   ├── eval_105_report.md
│   └── eval_105_results.json
├── assets/
│   ├── pregate_benchmark_results.png
│   └── scout_training_metrics.png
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
| `results/benchmark_results.json` | Raw machine-readable Stage 4 benchmark telemetry backing Tables 1 and 2. |
| `results/eval_105_report.md` | Per-domain performance, cosine similarity, and audit findings from the 105-prompt Instruct benchmark (Table 3). |
| `results/eval_105_results.json` | Raw machine-readable telemetry and outputs for all 105 Instruct prompts. |
| `assets/pregate_benchmark_results.png` | 2x2 MLSys summary figure (ablation throughput, per-layer hit rate, Pareto frontier, latency breakdown). |
| `assets/scout_training_metrics.png` | Stage 2 `ScoutNet` convergence, Recall@K evaluation, and per-layer decay curves. |
| `requirements.txt` | Python package dependencies. |

---

## License

Released under the [MIT License](LICENSE).

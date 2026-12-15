# PreGate: Predictive Lookahead Expert Offloading for Memory-Constrained MoE Inference

[![PyTorch 2.14+](https://img.shields.io/badge/PyTorch-2.14%2B-ee4c2c?style=flat-square)](https://pytorch.org/)
[![CUDA 13](https://img.shields.io/badge/CUDA-13.0-76b900?style=flat-square)](https://developer.nvidia.com/cuda-toolkit)
[![Architecture sm_120](https://img.shields.io/badge/Arch-Blackwell%20sm__120-0071c5?style=flat-square)](https://www.nvidia.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

**PreGate** eliminates the zero-lookahead stall in memory-constrained Mixture-of-Experts (MoE) inference by predicting downstream routing paths from early-layer hidden states and pacing asynchronous host-to-device (H2D) PCIe DMA transfers behind active GPU compute. Evaluated across 4-cycle benchmarks on `allenai/OLMoE-1B-7B-0924` (`16` layers, `64` experts per layer, `top-8` active routing), PreGate offloads 14 of 16 expert layers (`L2-L15`) to pinned DDR5 memory, slashes peak GPU memory down to **`4.01-5.32 GiB`** (`61.8%-71.2%` VRAM reduction vs. `13.91 GiB` Stock resident execution), sustains up to **`92.07%` decode cache hit rates (`43.19 tok/s`)**, and reproduces **`320/320` (`100.00%`) bit-exact greedy token parity** against unmodified Stock `OLMoE` on both Base and Instruct models.

### Headline Telemetry (RTX 5080 16 GB + Ryzen 7 9800X3D, 4-Cycle Averages)

* **61.8% - 71.2% Peak VRAM Reduction:** Cuts peak reserved VRAM from `13.91 GiB` (Stock resident baseline; `14.41 GiB` pre-KV peak) down to **`5.32 GiB`** at `K=16` (`8.59 GiB` freed; `5.54 GiB` max across a `51,964`-token 105-prompt sweep) and **`4.01 GiB`** at `K=8`, while `K=24` (`6.63 GiB`, `-52.3%`) delivers **`47.38 tok/s` decode (`43.19 tok/s` overall) at `91.81%-92.07%` cache hit rate**.
* **100.00% Bit-Exact Stock Token Parity:** By pairing contiguous split `gate_up_buf`/`down_buf` caches with Stock-matched single-token `torch.bmm` decode and FP32-accumulated chunked `F.grouped_mm` prefill, `bf16` PreGate matches **`320/320` (`100.00%`)** greedy tokens on both Base and Instruct reference suites.
* **3-Stage Progressive Lookahead Cascade (`L1 -> L6 -> L11`):** Taps Layer 1 via `ScoutNet` (`85.60 us`), refines mid/deep manifests at Layer 6 via `MidGuard` (`70.4 us`) and at Layer 11 via `DriftGuard` (`71.6 us`), reaching **`93.44%-93.65%` Recall@12 (`96.82%` Recall@16)** in offline validation and **`87.01%-87.92%`** end-to-end runtime decode cache hits (`87.86%-88.23%` on `L13-L15` at `K=16`, `92.41%-92.49%` at `K=24`).
* **Sliding-Horizon DMA Pacing & 2-Tier SLRU Hot Spine:** Masks **`97.4%-98.6%`** of scheduled async H2D transfers behind active layer compute (`62.56-80.14 ms` exposed barrier wait vs. `2,795.69-3,390.47 ms` async DMA at `K=16`), cutting exposed PCIe stall by **`76.0%-76.5%`** (`27.6 ms/tok -> 6.48-6.62 ms/tok`) and lifting throughput **`+64%-+68%`** over Naive Sync offloading (`22.86 -> 38.30 tok/s` Base, `22.89 -> 37.49 tok/s` Instruct; **`+30.1%` faster** on 105-prompt Instruct eval than v1 while using **`1.15 GiB` less VRAM**).
* **Pre-Packed Cold Start + Dual BF16/INT8 Transport:** `pregate_resident.safetensors` + `pregate_offload_{bf16,int8}.bin` drops cold model load from `14-22s` down to **`7.07-7.53s`** (`bf16`, `10.50 GiB` pinned DDR5) or **`3.30s`** (`--transport int8`, `5.26 GiB` pinned DDR5).

---

## System Architecture

![PreGate Systems Evaluation](assets/pregate_benchmark_results.png)

In unmodified `bfloat16` inference, `OLMoE-1B-7B` packs 64 experts per layer into 3D tensors (`gate_up_proj` and `down_proj`), occupying `13.91-14.41 GiB` reserved VRAM even at short contexts. Naive expert offloading stalls at every layer boundary because router decisions arrive at `0 ms` notice immediately before the FFN executes. PreGate replaces reactive demand paging with a pipelined runtime across five layers of coordination:

1. **Zero-Copy Pre-Packed Loader & `PinnedExpertPool` (`scripts/03_async_engine.py`)**
   Keeps only Layers `0-1` experts and shared attention/norm/router parameters on GPU, storing all `14 x 64` experts of `L2-L15` in contiguous page-locked host RAM (`cuMemHostAlloc`). Supports both lossless **`bf16`** (`12.00 MiB/expert`, `10.50 GiB` total) and symmetric per-row **`int8`** transport (`6.01 MiB/expert`, `5.26 GiB` total with vectorized GPU dequantization via isolated `StreamStagingBuffers`). After an initial `safetensors` pack build, subsequent launches stream pre-packed binary slabs straight into pinned DDR5 and GPU VRAM (`7.07-7.53s` BF16 / `3.30s` INT8).

2. **3-Stage Lookahead Cascade (`L1 ScoutNet` -> `L6 MidGuard` -> `L11 DriftGuard`, `scripts/02_train_scout.py`)**
   Multi-tap predictors (`WideLinearSkip`: `LayerNorm -> GELU bottleneck + linear router skip`, trained with Gaussian activation noise and `pos_weight=1.35` on `~24.2K` multi-domain tokens) progressively refresh routing manifests down the transformer stack:
   ```text
   Layer 1  (h1)  ──► ScoutNet    (3.72M params, 85.6 us) ──► Initial L2..L15 predictions (queues L2, L3)
   Layer 6  (h6)  ──► MidGuard    (2.04M params, 70.4 us) ──► Cosine drift check -> fuses L8..L15 prior
   Layer 11 (h11) ──► DriftGuard  (1.26M params, 71.6 us) ──► Cosine drift check -> fuses L13..L15 prior
   ```
   Offline sequence-aware validation Recall (`L2..L15`):
   - Static Frequency Baseline: `26.15%` R@8 | `35.26%` R@12 | `43.74%` R@16 (`Base`)
   - `ScoutNet` Only (`L1` Tap): `78.49%` R@8 | `89.84%` R@12 | `94.36%` R@16 (`Base`)
   - **Full 3-Stage Cascade (`L1+L6+L11`)**: **`83.36%` R@8 | `93.65%` R@12 | `96.82%` R@16** (`Base`), reaching **`94.54%` R@12** after `MidGuard` and **`96.56%` R@12 (`98.66%` R@16)** on `L13-L15` after `DriftGuard` (`93.44%` R@12 / `96.82%` R@16 overall on `Instruct`).

   ![ScoutNet Training Metrics](assets/scout_training_metrics.png)

3. **2-Tier Segmented LRU (`SLRU`) & Split Contiguous Buffers (`LayerSlotCache`)**
   Separates each layer's `K` GPU slots into contiguous `[K, 2*inter, hidden]` (`gate_up_buf`) and `[K, hidden, inter]` (`down_buf`) tensors managed by a Protected Hot Spine (`protected_cap = K // 2`, immune to speculative overwrite) and a Probation Queue (`probation_cap = K - K // 2`) for unverified prefetches. This prevents diffuse lookahead bursts from evicting persistently active stem experts.

4. **Sliding-Horizon DMA Pacing (`PREFETCH_HORIZON = 2`)**
   Instead of saturating the single GPU H2D Copy Engine with a 14-layer speculative burst at Layer 1, `PreGateCoordinator` stages only `[L2, L3]` at Layer 1 and enqueues Layer `L+2` *after* Layer `L` resolves any demand misses and queues its compute kernels. Layers `L8..L15` hold until `L6 MidGuard` executes and `L13..L15` hold until `L11 DriftGuard` executes, preventing wasted double-transfers while keeping `prefetch_stream` clear for urgent misses.

5. **Exact-Kernel Decode & Prefill Execution (`PreGateExpertsModule`)**
   - **Single-Token Decode (`T = 1`):** Gathers the 8 active expert slices into contiguous `[8, ...]` views and executes `torch.bmm` + `.view(1, 8, H).sum(dim=1)` matching `OLMoE`'s native `batched_mm` accumulation order.
   - **Multi-Token Prefill (`T > 1`):** Bypasses speculative decode prefetching (eliminating TTFT bloat) and executes `F.grouped_mm` directly if all active experts fit within `K`, or chunked `F.grouped_mm` accumulated in `float32` while preserving the `SLRU` hot spine.

---

## Benchmark & Ablation Studies

All benchmarks ran across **4 independent cycles** in isolated CUDA worker subprocesses ([`scripts/04_benchmark.py`](scripts/04_benchmark.py) `--cycles 4`) on identical prompts (`320` generated tokens per cycle, re-seeded cache state before each cycle) on both `allenai/OLMoE-1B-7B-0924` (Base) and `allenai/OLMoE-1B-7B-0924-Instruct` (Instruct).

### PCIe Host-to-Device Bandwidth Probe

Measured directly between DDR5 system RAM and RTX 5080 GDDR7:

| Transfer Size | Pageable Latency | Pageable Bandwidth | Pinned DDR5 Latency | Pinned DDR5 Bandwidth |
| :--- | ---: | ---: | ---: | ---: |
| `12 MiB` (1 expert slice) | `0.368 ms` | `34.17 - 34.20 GB/s` | `0.331 - 0.361 ms` | `34.89 - 38.06 GB/s` |
| `192 MiB` (16-expert burst) | `7.663 - 7.833 ms` | `25.70 - 26.27 GB/s` | `5.394 - 6.065 ms` | `33.20 - 37.33 GB/s` |

### Table 1A: Base Model (`OLMoE-1B-7B-0924`) — Stock vs. 4-Way Ablation (`K = 16`, `L2-L15` Offloaded, 4 Cycles)

| Configuration | Peak VRAM (GiB) | TTFT (ms) | Decode Hit (%) | L13-15 Hit (%) | Exposed Stall (ms/tok) | Decode Speed (tok/s) | Overall Speed (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock OLMoE (Resident VRAM)* | 13.91 | 37.6 ± 4.2 | 100% resident | 100% resident | 0.00 | 74.31 ± 0.66 | 72.28 ± 0.96 |
| Naive Sync Offload | 5.32 | 204.4 ± 4.4 | 0.00% | 0.00% | 27.59 | 24.29 ± 0.00 | 22.86 ± 0.04 |
| Static Popularity Cache | 5.32 | 183.2 ± 4.8 | 68.73% | 70.21% | 10.00 | 42.01 ± 0.14 | 38.00 ± 0.22 |
| PreGate (`ScoutNet` Only) | 5.32 | 180.7 ± 1.2 | 84.92% | 81.71% | 7.11 | 42.88 ± 0.23 | 38.73 ± 0.22 |
| PreGate (Full 3-Stage Cascade) | 5.32 | 180.3 ± 1.0 | 87.01% | 87.86% | 6.48 | 42.34 ± 0.18 | 38.30 ± 0.15 |

*\*Stock resident baseline allocates `13.03 GiB` / reserves `13.91 GiB` (`6.26s` load). PreGate BF16 `K=16` reserves `5.32 GiB` (`5.18 GiB` alloc, `-61.8%` VRAM), loads in `7.38s` (`prepacked`), hides `97.76%` of async DMA, and matches **`320/320` (`100.00%`)** greedy baseline tokens.*

### Table 1B: Instruct Model (`OLMoE-1B-7B-0924-Instruct`) — Stock vs. 4-Way Ablation (`K = 16`, `L2-L15` Offloaded, 4 Cycles)

![PreGate Instruct Systems Evaluation](assets/pregate_benchmark_results_instruct.png)

| Configuration | Peak VRAM (GiB) | TTFT (ms) | Decode Hit (%) | L13-15 Hit (%) | Exposed Stall (ms/tok) | Decode Speed (tok/s) | Overall Speed (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock OLMoE-Instruct (Resident)* | 13.91 | 37.2 ± 2.9 | 100% resident | 100% resident | 0.00 | 74.44 ± 0.23 | 72.42 ± 0.45 |
| Naive Sync Offload | 5.32 | 206.5 ± 4.6 | 0.00% | 0.00% | 27.63 | 24.34 ± 0.05 | 22.89 ± 0.09 |
| Static Popularity Cache | 5.32 | 182.0 ± 5.0 | 61.27% | 63.64% | 11.88 | 38.87 ± 0.10 | 35.47 ± 0.19 |
| PreGate (`ScoutNet` Only) | 5.32 | 181.5 ± 1.0 | 86.25% | 83.29% | 7.19 | 41.90 ± 0.19 | 37.92 ± 0.13 |
| PreGate (Full 3-Stage Cascade) | 5.32 | 182.3 ± 1.6 | 87.92% | 88.23% | 6.62 | 41.41 ± 0.21 | 37.49 ± 0.20 |

*PreGate BF16 `K=16` Instruct matches **`320/320` (`100.00%`)** greedy Stock tokens (`7.13s` load time vs. `6.28s` Stock), reduces exposed PCIe stall by `44.3%` below Static Popularity (`6.62 vs. 11.88 ms/tok`), and improves `L13-15` hit rates by `+24.59` percentage points over Static (`+4.94` points over `ScoutNet` alone).*

### Table 2: VRAM-Throughput Pareto Sweep & Architecture Progression (`4 Cycles`)

| Model | K Slots | VRAM Alloc (GiB) | VRAM Reserved (GiB) | TTFT (ms) | Decode Hit (%) | L13-15 Hit (%) | PCIe Stall (ms/tok) | Decode Speed (tok/s) | Overall Speed (tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 8 | 3.86 | 4.01 | 241.7 ± 2.0 | 63.93% | 65.00% | 12.30 | 34.14 ± 0.14 | 30.62 ± 0.14 |
| Base | 12 | 4.52 | 4.67 | 204.0 ± 0.6 | 80.68% | 81.73% | 8.35 | 39.04 ± 0.14 | 35.15 ± 0.11 |
| Base | 16 | 5.18 | 5.32 | 180.3 ± 1.0 | 87.01% | 87.86% | 6.48 | 42.34 ± 0.18 | 38.30 ± 0.15 |
| Base | 24 | 6.49 | 6.63 | 149.6 ± 1.4 | 91.81% | 92.49% | 4.22 | 47.38 ± 0.22 | 43.19 ± 0.22 |
| Instruct | 8 | 3.86 | 4.01 | 244.6 ± 1.4 | 65.06% | 66.11% | 11.93 | 34.40 ± 0.13 | 30.79 ± 0.12 |
| Instruct | 12 | 4.52 | 4.67 | 205.4 ± 0.8 | 81.94% | 82.96% | 8.32 | 39.02 ± 0.16 | 35.10 ± 0.12 |
| Instruct | 16 | 5.18 | 5.32 | 182.3 ± 1.6 | 87.92% | 88.23% | 6.62 | 41.41 ± 0.21 | 37.49 ± 0.20 |
| Instruct | 24 | 6.49 | 6.63 | 148.3 ± 0.9 | 92.07% | 92.41% | 4.38 | 46.23 ± 0.28 | 42.28 ± 0.25 |

**Transport Option (`--transport int8`):** On Base (`K=16`), symmetric per-row `int8` transport cuts the pinned DDR5 warehouse by **`50%` (`10.50 -> 5.26 GiB`)**, loads from pre-packed cache in **`3.30s`**, reserves `5.38 GiB` VRAM, overlaps `98.9%` of async DMA, and runs `33.66 tok/s` (`85.92%` decode hit, `213/320` exact BF16 greedy tokens; WikiText-2 PPL delta `-0.0035` in `L4-15` offline validation).

### Table 3: 105-Prompt Multi-Domain Instruct Evaluation (`OLMoE-1B-7B-0924-Instruct`, `K = 16`)

Across 105 standalone prompts spanning 10 domains (`51,964` total generated tokens via [`scripts/07_eval_105.py`](scripts/07_eval_105.py); domain breakdown in [`results/eval_105_report.md`](results/eval_105_report.md)), PreGate completes every response with `0` runtime anomalies:

| Metric | Value | Notes |
| :--- | ---: | :--- |
| Prompts / Generated Tokens | `105 / 51,964` | `1,396.6s` total wall time (up to `1,171` tokens per prompt) |
| Mean Throughput | `37.30 tok/s` | Peak domain throughput `40.35 tok/s` (Mathematics) |
| Mean Decode Cache Hit Rate (`L2-L15`) | `86.39%` | Domain range `83.40%` (Creative Writing) to `89.36%` (Mathematics) |
| Mean Deep-Layer Hit Rate (`L13-L15`) | `86.36%` | Domain range `81.75%` to `90.02%` |
| Aggregate Async Prefetch DMA Overlap | `98.65%` | `596,023.4 ms` scheduled DMA vs. `8,050.41 ms` exposed wait |
| Max Peak Reserved VRAM | `5.54 GiB` | `-60.2%` below Stock `13.91 GiB` across all 105 long-context runs |

---

## Future Applications & Scaling Roadmap

1. **Zero-Sync CUDA Graphs & Device-Side Cache Indexing:** Moving SLRU slot lookups, hit bitmasks, and cascade thresholds into custom Triton/CUDA kernels removes the remaining `~0.73 ms/tok` Python/D2H round-trips (`masked_idx.cpu()`, `cos_sim.item()`), letting `Full 3-Stage Cascade` overtake `ScoutNet Only` end-to-end throughput directly (`+0.63 ms/tok` saved PCIe stall is currently masked by host sync).
2. **70B-120B Consumer Workstation Serving on 16-24 GB GPUs:** With `L2..L_max` expert pools pinned in DDR5 (`64-128 GB`) and a bounded `K`-slot GPU hot cache, lookahead routing predictability allows large sparse MoE models (e.g., Qwen-MoE or Mixtral-8x22B scale) to execute interactively where resident VRAM loads hit `OutOfMemoryError`.
3. **Three-Tier HBM -> CXL/DDR5 -> NVMe Offloading:** Pairing `PreGateCoordinator` horizon windows across CXL 3.0 memory expanders and `io_uring`/GPUDirect Storage NVMe backing tiers scales cleanly when prefetch lookahead stays proportional to storage latency.
4. **Joint Speculative Decoding & Batch Prefetching:** Running draft-token verification batches of `4-8` tokens enables amortized single-DMA expert transfers over shared active experts across adjacent draft positions.

---

## Honest Engineering Limitations

* **Hardware Testbed Disclosure:** All benchmarks were captured on an **NVIDIA GeForce RTX 5080** (`16303 MiB`, Blackwell `sm_120`), **AMD Ryzen 7 9800X3D**, and **32 GiB DDR5-6000** (`pcie_gen_current=5, pcie_width=16`, `33.20-37.33 GB/s` 192 MiB pinned burst). Slower PCIe links (`Gen 4 x8` / `Gen 3` risers) reduce raw H2D bandwidth proportionally and amplify the value of higher `K` or `--transport int8`.
* **Batch-Size Sparsity Collapse:** At `batch_size = 1`, `top-8` routing touches `12.5%` of each layer (`8/64`). At large serving batch sizes (`>= 32`), the union of active experts per step approaches `100%`, saturating PCIe bandwidth regardless of prediction accuracy. PreGate targets low-batch local serving and high-sparsity MoEs.
* **Single Copy Engine & Cascade Overhead:** Because GeForce GPUs expose one hardware H2D Copy Engine and Python hooks trigger small D2H syncs (`masked_idx.cpu()`, `cos_sim.item()`), enabling `MidGuard` (`L6`) + `DriftGuard` (`L11`) lowers exposed PCIe stall (`6.48 vs. 7.11 ms/tok` Base) and boosts `L13-15` hit rate (`+6.15%`), while adding `+0.60 ms/tok` Python/GPU guard overhead (`38.30 vs. 38.73 tok/s` overall at `K=16`).
* **Prefill / TTFT Trade-off:** Multi-token prompt prefills touch broad expert subsets (`~27%` prefill hit rate at `K=16`), increasing Time-To-First-Token from `37.2-37.6 ms` (Stock resident) to `180.3-182.3 ms` at `K=16` (`148.3-149.6 ms` at `K=24`).

---

## Related Work & Distinction

* **Pre-gated MoE (Hwang, Rhu et al., ISCA 2024, [arXiv:2308.12066](https://arxiv.org/abs/2308.12066)):** While Hwang et al. modify/replace MoE gating routers and fine-tune the model so earlier layers pre-gate downstream experts, **PreGate** leaves original model weights and routers completely unmodified. Instead, it uses external multi-tap predictors (`ScoutNet`, `MidGuard`, `DriftGuard`), sliding-horizon async H2D DMA pacing, and 2-tier `SLRU` caching to preserve **100.00% bit-exact Stock parity** (`320/320` greedy tokens on both Base and Instruct).

---

## Reproducibility & Quickstart

### 1. Environment Setup

Requires Python 3.11+, an NVIDIA GPU with CUDA 13 (`torch>=2.14.0` for Blackwell `sm_120`), and sufficient RAM to pin `10.50 GiB` BF16 (or `5.26 GiB` INT8 via `--transport int8`; `32 GiB` DDR5 recommended).

```bash
git clone https://github.com/makkaraayush/PreGate.git
cd PreGate

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux: source venv/bin/activate

pip install --pre torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

### 2. Execution Pipeline

```bash
# Stage 1: Harvest Layer 1/6/11 hidden states + L2-L15 routing labels (~7s)
python scripts/01_inspect_and_harvest.py --model both

# Stage 2: Train 3-Stage Lookahead Cascade (ScoutNet L1 + MidGuard L6 + DriftGuard L11, ~15s)
python scripts/02_train_scout.py --model base
python scripts/02_train_scout.py --model instruct

# Stage 3: Verify async engine, build pre-packed cache, and check 100% Stock token parity
python scripts/03_async_engine.py --model base       # optional: --transport int8
python scripts/03_async_engine.py --model instruct

# Stage 4: Run PCIe bandwidth probe, 4-way ablation (K=16), and Pareto sweep (K=8..24)
python scripts/04_benchmark.py --model base --cycles 4
python scripts/04_benchmark.py --model instruct --cycles 4

# Stage 5: Interactive streaming chat with live telemetry or Stock vs. PreGate comparison
python scripts/05_chat.py --model auto --k 16 --transport bf16
python scripts/05_chat.py --model instruct --compare --k 16 --prompt "Explain asynchronous CUDA streams:"

# Stage 6: Local Web UI (SSE streaming chat, model/K/transport switcher, live telemetry, compare tab)
python scripts/06_ui.py --model auto --port 7860 --k 16
# Or double-click launch_ui.bat on Windows

# Stage 7: 105-prompt multi-domain Instruct stress test & domain routing analysis
python scripts/07_eval_105.py --model instruct --k 16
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
├── checkpoints/                          # gitignored (*.pt, *.bin, *.safetensors)
├── .gitignore
├── launch_ui.bat
├── LICENSE
├── README.md
└── requirements.txt
```

---

## License

Released under the [MIT License](LICENSE).

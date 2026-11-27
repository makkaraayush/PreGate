"""
Stage 4: PreGate Quantitative Benchmark Suite, 4-Way Ablation & Pareto Sweep.

Runs isolated CUDA-process benchmarks on RTX 5080 + Ryzen 7 9800X3D across:
  1. PCIe H2D Microbenchmark: Pageable vs. Page-Locked Pinned DDR5 transfer speed.
  2. 4-Way Architectural Ablation (K = 16 slots/layer):
       - Naive Sync Offload      (0% hit rate, synchronous demand fetch on compute stream)
       - Static Popularity Cache (K=16 LRU seeded from dataset frequencies, no prefetch)
       - PreGate (ScoutNet Only) (K=16 async DMA prefetch at Layer 3, DriftGuard off)
       - PreGate (Full Triple-AI)(K=16 ScoutNet + Layer 11 DriftGuard + async DMA)
  3. VRAM-Throughput Pareto Sweep (Full Triple-AI across K = 8, 12, 16, 24 slots/layer).

Outputs:
  - benchmark_results.json       : Full quantitative metrics & Markdown table data
  - pregate_benchmark_results.png: 2x2 MLSys benchmark visualization
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_JSON_PATH = os.path.join(REPO_ROOT, "results", "benchmark_results.json")
PLOT_PATH = os.path.join(REPO_ROOT, "assets", "pregate_benchmark_results.png")
os.makedirs(os.path.dirname(RESULTS_JSON_PATH), exist_ok=True)
os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)
ENGINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_async_engine.py")


def load_engine_module():
    spec = importlib.util.spec_from_file_location("pregate_engine", ENGINE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pregate_engine"] = mod
    spec.loader.exec_module(mod)
    return mod


def measure_pcie_bandwidth() -> dict[str, float]:
    """
    Measure true H2D PCIe DMA throughput for 12 MiB (1 expert) and 192 MiB (16 experts)
    comparing normal pageable DDR5 RAM vs. page-locked pinned DDR5 RAM.
    """
    device = torch.device("cuda")
    # Warm up PCIe link from idle P-state into active Gen4/Gen5 state + CUDA context
    warm_src = torch.empty((16, 2048, 2048), dtype=torch.bfloat16, pin_memory=True)
    warm_dst = torch.empty_like(warm_src, device=device)
    for _ in range(5):
        warm_dst.copy_(warm_src, non_blocking=False)
    torch.cuda.synchronize()
    del warm_src, warm_dst

    results: dict[str, float] = {}
    configs = [
        ("single_expert_12mib", (1, 3072, 2048), 40),
        ("burst_16_experts_192mib", (16, 3072, 2048), 10),
    ]
    for label, shape, iters in configs:
        total_bytes = int(torch.Size(shape).numel() * 2)  # bfloat16 = 2 bytes
        for pinned in (False, True):
            host = torch.empty(shape, dtype=torch.bfloat16, pin_memory=pinned)
            host.zero_()
            dst = torch.empty(shape, dtype=torch.bfloat16, device=device)
            # Warmup
            dst.copy_(host, non_blocking=pinned)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(iters):
                dst.copy_(host, non_blocking=pinned)
            if label == "burst_16_experts_192mib" and pinned:
                # Query active PCIe link generation while DMA engine is awake
                try:
                    out = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=5,
                    ).strip()
                    parts = [p.strip() for p in out.split(",")]
                    if len(parts) == 3:
                        results["pcie_gen_current"] = int(parts[0])
                        results["pcie_gen_max"] = int(parts[1])
                        results["pcie_width"] = int(parts[2])
                except Exception:
                    pass
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / iters
            gb_s = (total_bytes / 1e9) / dt
            kind = "pinned" if pinned else "pageable"
            results[f"{label}_{kind}_ms"] = round(dt * 1000.0, 3)
            results[f"{label}_{kind}_gb_s"] = round(gb_s, 2)
            del host, dst

    return results


def compute_static_popularity_seeds() -> dict[int, list[int]]:
    """Compute top-most-frequent expert IDs per layer (L4..L15) from scout_dataset.pt."""
    payload = torch.load("scout_dataset.pt", map_location="cpu", weights_only=True)
    Y = payload["Y"]  # [N, 12, 64]
    freq = Y.sum(dim=0)  # [12, 64]
    seeds: dict[int, list[int]] = {}
    for idx in range(12):
        layer_num = 4 + idx
        order = torch.argsort(freq[idx], descending=True).tolist()
        seeds[layer_num] = order
    return seeds


def run_worker(mode: str, k_slots: int) -> dict[str, Any]:
    """
    Execute one isolated benchmark configuration in its own CUDA process so Peak VRAM
    (allocated & reserved) and cache states have zero cross-run contamination.
    """
    eng = load_engine_module()
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(eng.MODEL_ID)

    if mode == "baseline_vram":
        from transformers import AutoModelForCausalLM

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_model = AutoModelForCausalLM.from_pretrained(
            eng.MODEL_ID, dtype=torch.bfloat16, device_map="auto"
        )
        base_model.eval()
        embed_dev = base_model.model.embed_tokens.weight.device
        with torch.inference_mode():
            warm_enc = tokenizer("Warmup prompt:", return_tensors="pt")
            _ = base_model.generate(
                input_ids=warm_enc["input_ids"].to(embed_dev),
                attention_mask=warm_enc["attention_mask"].to(embed_dev),
                max_new_tokens=3,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        gen_toks = 0
        t0 = time.perf_counter()
        with torch.inference_mode():
            for prompt in eng.TEST_PROMPTS:
                enc = tokenizer(prompt, return_tensors="pt")
                g = base_model.generate(
                    input_ids=enc["input_ids"].to(embed_dev),
                    attention_mask=enc["attention_mask"].to(embed_dev),
                    max_new_tokens=eng.MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
                gen_toks += int(g.shape[1] - enc["input_ids"].shape[1])
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
        res_mb = torch.cuda.max_memory_reserved() / (1024**2)
        return {
            "mode": "baseline_vram",
            "k_slots": 64,
            "peak_vram_alloc_mb": round(alloc_mb, 2),
            "peak_vram_alloc_gib": round(alloc_mb / 1024.0, 2),
            "peak_vram_reserved_mb": round(res_mb, 2),
            "peak_vram_reserved_gib": round(res_mb / 1024.0, 2),
            "overall_decode_hit_rate_pct": 100.0,
            "deep_l13_l15_hit_rate_pct": 100.0,
            "exposed_pcie_stall_ms_per_tok": 0.0,
            "throughput_tok_s": round(gen_toks / dt, 2),
            "gen_elapsed_sec": round(dt, 2),
            "generated_tokens": gen_toks,
        }

    drift_ckpt = torch.load(eng.DRIFT_CKPT_PATH, map_location="cpu", weights_only=True)
    baseline_refs = torch.load(eng.BASELINE_REF_PATH, map_location="cpu", weights_only=True)

    enable_scout = mode in ("scout_only", "full_triple_ai")
    enable_drift = mode == "full_triple_ai"
    stateless_naive = mode == "naive_sync"
    static_seeds = compute_static_popularity_seeds() if mode == "static_popularity" else None

    model, coordinator, pinned_pool, vram_cache, hook_handles = eng.build_pregate_engine(
        drift_ckpt=drift_ckpt,
        device=device,
        cache_slots=k_slots,
        enable_scout=enable_scout,
        enable_drift_guard=enable_drift,
        stateless_naive=stateless_naive,
        static_seed_experts=static_seeds,
    )

    # Warm up CUDA kernels & reset peak VRAM/telemetry counters before timing
    with torch.inference_mode():
        warm_enc = tokenizer("Warmup prompt:", return_tensors="pt")
        _ = model.generate(
            input_ids=warm_enc["input_ids"].to(device),
            attention_mask=warm_enc["attention_mask"].to(device),
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Re-seed static popularity cache cleanly after 3-token warmup if testing static mode
    if static_seeds is not None:
        for layer_idx in eng.OFFLOADED_LAYERS:
            vram_cache.prefetch_layer(
                layer_idx, static_seeds[layer_idx][:k_slots], pinned_pool, coordinator.prefetch_stream
            )
        torch.cuda.synchronize()

    coordinator.telemetry = eng.RuntimeTelemetry()

    generated_tokens = 0
    matched_tokens = 0
    t_gen0 = time.perf_counter()
    with torch.inference_mode():
        for i, prompt in enumerate(eng.TEST_PROMPTS):
            enc = tokenizer(prompt, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=eng.MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            new_toks = gen[0, input_ids.shape[1] :].cpu()
            generated_tokens += int(new_toks.numel())
            ref_toks = baseline_refs["outputs"][i]["new_tokens"]
            matched_tokens += int((new_toks == ref_toks).sum().item())

    coordinator.telemetry.finalize_cuda_timings()
    gen_elapsed_sec = time.perf_counter() - t_gen0

    for h in hook_handles:
        h.remove()

    tel = coordinator.telemetry
    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
    peak_res_mb = torch.cuda.max_memory_reserved() / (1024**2)

    decode_hit_pct = 100.0 * tel.decode_expert_hits / max(1, tel.decode_expert_lookups)
    deep_hits = sum(tel.per_layer_decode_hits[l] for l in (13, 14, 15))
    deep_lookups = sum(tel.per_layer_decode_lookups[l] for l in (13, 14, 15))
    deep_hit_pct = 100.0 * deep_hits / max(1, deep_lookups)

    early_hits = sum(tel.per_layer_decode_hits[l] for l in range(4, 13))
    early_lookups = sum(tel.per_layer_decode_lookups[l] for l in range(4, 13))
    early_hit_pct = 100.0 * early_hits / max(1, early_lookups)

    # Exposed PCIe stall includes BOTH wait_event stall for prefetch_stream AND synchronous miss DMA copies
    total_exposed_stall_ms = tel.total_exposed_wait_ms + tel.total_exposed_miss_dma_ms
    decode_steps = max(1, tel.decode_expert_lookups // (12 * 8))
    exposed_stall_ms_per_tok = total_exposed_stall_ms / decode_steps
    scout_drift_ms_per_tok = (tel.total_scout_ms + tel.total_drift_ms) / max(1, tel.scout_invocations)
    async_dma_ms_per_tok = tel.total_dma_ms / max(1, decode_steps)
    mean_latency_ms_per_tok = (gen_elapsed_sec * 1000.0) / max(1, generated_tokens)
    throughput_tok_s = generated_tokens / gen_elapsed_sec

    per_layer_hit_pct = {
        f"L{l}": round(100.0 * tel.per_layer_decode_hits[l] / max(1, tel.per_layer_decode_lookups[l]), 2)
        for l in eng.OFFLOADED_LAYERS
    }

    return {
        "mode": mode,
        "k_slots": k_slots,
        "peak_vram_alloc_mb": round(peak_alloc_mb, 2),
        "peak_vram_alloc_gib": round(peak_alloc_mb / 1024.0, 2),
        "peak_vram_reserved_mb": round(peak_res_mb, 2),
        "peak_vram_reserved_gib": round(peak_res_mb / 1024.0, 2),
        "overall_decode_hit_rate_pct": round(decode_hit_pct, 2),
        "early_l4_l12_hit_rate_pct": round(early_hit_pct, 2),
        "deep_l13_l15_hit_rate_pct": round(deep_hit_pct, 2),
        "prefill_hit_rate_pct": round(100.0 * tel.prefill_expert_hits / max(1, tel.prefill_expert_lookups), 2),
        "exposed_wait_ms": round(tel.total_exposed_wait_ms, 2),
        "exposed_miss_dma_ms": round(tel.total_exposed_miss_dma_ms, 2),
        "exposed_pcie_stall_ms_total": round(total_exposed_stall_ms, 2),
        "exposed_pcie_stall_ms_per_tok": round(exposed_stall_ms_per_tok, 2),
        "async_dma_ms_per_tok": round(async_dma_ms_per_tok, 2),
        "scout_drift_ms_per_tok": round(scout_drift_ms_per_tok, 3),
        "mean_latency_ms_per_tok": round(mean_latency_ms_per_tok, 2),
        "total_async_dma_ms": round(tel.total_dma_ms, 2),
        "throughput_tok_s": round(throughput_tok_s, 2),
        "gen_elapsed_sec": round(gen_elapsed_sec, 2),
        "generated_tokens": generated_tokens,
        "matched_tokens": matched_tokens,
        "drift_checks": tel.drift_checks,
        "drift_triggers": tel.drift_triggers,
        "per_layer_decode_hit_pct": per_layer_hit_pct,
    }


def spawn_worker(mode: str, k_slots: int) -> dict[str, Any]:
    """Run one benchmark configuration in an isolated subprocess and parse its JSON result."""
    print(f"\n>>> Benchmarking mode='{mode}', K={k_slots} slots/layer...")
    last_err = ""
    for attempt in range(2):
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--worker", mode, "--k", str(k_slots)],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.startswith("WORKER_JSON:"):
                    res = json.loads(line[len("WORKER_JSON:") :])
                    print(
                        f"    Peak VRAM={res['peak_vram_reserved_gib']:.2f} GiB ({res['peak_vram_alloc_gib']:.2f} GiB alloc) | "
                        f"Decode Hit={res['overall_decode_hit_rate_pct']:.2f}% (L13-15={res['deep_l13_l15_hit_rate_pct']:.2f}%) | "
                        f"Stall={res['exposed_pcie_stall_ms_per_tok']:.2f} ms/tok | "
                        f"Speed={res['throughput_tok_s']:.2f} tok/s"
                    )
                    # Allow Windows kernel/WDDM a moment to reclaim 9 GiB locked pages before next worker
                    time.sleep(2.0)
                    return res
        last_err = f"returncode={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        time.sleep(4.0)
    raise RuntimeError(f"Worker {mode} K={k_slots} failed after retries:\n{last_err}")


def generate_benchmark_plot(data: dict[str, Any]) -> None:
    """Create a 2x2 MLSys-style summary visualization saved to pregate_benchmark_results.png."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=160)

    ablation = data["ablation_k16"]
    pareto = data["pareto_sweep"]
    pcie = data["pcie_bandwidth"]
    base_res_gib = data["baseline_unmodified"]["peak_vram_reserved_gib"]
    base_tok_s = data["baseline_unmodified"]["throughput_tok_s"]

    labels_short = ["Naive Sync\nOffload", "Static\nPopularity", "PreGate\n(ScoutNet)", "PreGate\n(Full Triple-AI)"]
    colors_ab = ["#7f7f7f", "#d95f02", "#2b8cbe", "#1b9e77"]

    # Panel A: 4-Way Throughput & Exposed PCIe Stall
    ax = axes[0, 0]
    x = list(range(len(ablation)))
    tok_vals = [r["throughput_tok_s"] for r in ablation]
    stall_vals = [r["exposed_pcie_stall_ms_per_tok"] for r in ablation]

    bars = ax.bar(x, tok_vals, width=0.52, color=colors_ab, edgecolor="#222222", linewidth=0.7, zorder=3)
    ax.axhline(base_tok_s, color="#333333", linestyle="--", linewidth=1.2, label=f"Unmodified VRAM Baseline ({base_tok_s:.1f} tok/s)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, fontsize=9.5)
    ax.set_ylabel("Decode Throughput (tok/s)", fontsize=10.5, fontweight="bold")
    ax.set_title("A. 4-Way Architectural Ablation (K=16, 6.43 GiB VRAM)", fontsize=11.5, fontweight="bold")
    ax.set_ylim(0, max(tok_vals) * 1.28)
    for b, tv, sv in zip(bars, tok_vals, stall_vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            tv + max(tok_vals) * 0.03,
            f"{tv:.1f} tok/s\n({sv:.1f} ms/tok stall)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel B: Layer-by-Layer Decode Cache Hit Rate (L4..L15)
    ax = axes[0, 1]
    layers = list(range(4, 16))
    static_row = next(r for r in ablation if r["mode"] == "static_popularity")
    scout_row = next(r for r in ablation if r["mode"] == "scout_only")
    full_row = next(r for r in ablation if r["mode"] == "full_triple_ai")

    ax.plot(
        layers,
        [static_row["per_layer_decode_hit_pct"][f"L{l}"] for l in layers],
        marker="^",
        linewidth=2.0,
        color="#d95f02",
        label=f"Static Popularity Cache ({static_row['overall_decode_hit_rate_pct']:.1f}% avg)",
    )
    ax.plot(
        layers,
        [scout_row["per_layer_decode_hit_pct"][f"L{l}"] for l in layers],
        marker="s",
        linewidth=2.0,
        color="#2b8cbe",
        label=f"PreGate ScoutNet Only ({scout_row['overall_decode_hit_rate_pct']:.1f}% avg)",
    )
    ax.plot(
        layers,
        [full_row["per_layer_decode_hit_pct"][f"L{l}"] for l in layers],
        marker="o",
        linewidth=2.4,
        color="#1b9e77",
        label=f"PreGate Full Triple-AI ({full_row['overall_decode_hit_rate_pct']:.1f}% avg)",
    )
    ax.axvspan(12.6, 15.4, color="#fdb462", alpha=0.16, label="DriftGuard Zone (L13-L15)")
    ax.set_xticks(layers)
    ax.set_xlabel("OLMoE Layer Index", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Decode Cache Hit Rate (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("B. Layer-by-Layer Cache Hit Rate (L4 -> L15)", fontsize=11.5, fontweight="bold")
    ax.set_ylim(55, 100)
    ax.legend(loc="lower left", fontsize=8.5)

    # Panel C: VRAM-Throughput Pareto Sweep (K=8, 12, 16, 24)
    ax = axes[1, 0]
    vram_gib = [r["peak_vram_reserved_gib"] for r in pareto]
    p_tok = [r["throughput_tok_s"] for r in pareto]
    p_hits = [r["overall_decode_hit_rate_pct"] for r in pareto]
    k_vals = [r["k_slots"] for r in pareto]

    ax.plot(vram_gib, p_tok, marker="o", markersize=8, linewidth=2.4, color="#1b9e77", label="PreGate Pareto Frontier", zorder=4)
    ax.axvline(base_res_gib, color="#d62728", linestyle="--", linewidth=1.4, label=f"Unmodified OLMoE ({base_res_gib:.2f} GiB)")

    offset_cfg = {
        8: (6, -26, "center", "top"),
        12: (-14, 16, "center", "bottom"),
        16: (24, -18, "left", "top"),
        24: (16, 4, "left", "bottom"),
    }
    for xv, yv, kv, hv in zip(vram_gib, p_tok, k_vals, p_hits):
        ox, oy, ha_align, va_align = offset_cfg.get(kv, (0, 14, "center", "bottom"))
        ax.annotate(
            f"K={kv}\n{hv:.1f}% hit",
            xy=(xv, yv),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha_align,
            va=va_align,
            fontsize=8.5,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8),
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.95),
        )
    ax.set_xlabel("Peak Reserved VRAM (GiB)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Decode Throughput (tok/s)", fontsize=10.5, fontweight="bold")
    ax.set_title("C. VRAM vs. Throughput Pareto Sweep (K = 8..24)", fontsize=11.5, fontweight="bold")
    ax.set_xlim(min(vram_gib) - 1.3, base_res_gib + 1.1)
    ax.set_ylim(min(p_tok) - 4.3, max(p_tok) + 4.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.62, 0.05), fontsize=9, framealpha=0.95)

    # Panel D: Per-Token Latency Breakdown (Compute + Runtime vs Exposed PCIe Stall vs Predictor GPU)
    ax = axes[1, 1]
    stall_ms = [r["exposed_pcie_stall_ms_per_tok"] for r in ablation]
    pred_ms = [r["scout_drift_ms_per_tok"] for r in ablation]
    total_ms = [r["mean_latency_ms_per_tok"] for r in ablation]
    compute_ms = [max(0.0, tot - st - pr) for tot, st, pr in zip(total_ms, stall_ms, pred_ms)]

    ax.bar(x, compute_ms, width=0.52, label="Model Compute + Cache Lookup", color="#386cb0", edgecolor="#222222", linewidth=0.7, zorder=3)
    ax.bar(x, stall_ms, bottom=compute_ms, width=0.52, label="Exposed PCIe Stall (Sync + Wait)", color="#d95f02", edgecolor="#222222", linewidth=0.7, zorder=3)
    bottom_pred = [c + s for c, s in zip(compute_ms, stall_ms)]
    ax.bar(x, pred_ms, bottom=bottom_pred, width=0.52, label="ScoutNet + DriftGuard GPU", color="#1b9e77", edgecolor="#222222", linewidth=0.7, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, fontsize=9.5)
    ax.set_ylabel("Mean Latency per Token (ms)", fontsize=10.5, fontweight="bold")
    ax.set_title("D. Per-Token Latency Breakdown (ms/tok)", fontsize=11.5, fontweight="bold")
    ax.set_ylim(0, max(total_ms) * 1.24)
    for idx_b, (tot, st) in enumerate(zip(total_ms, stall_ms)):
        ax.text(idx_b, tot + max(total_ms) * 0.025, f"{tot:.1f} ms\n({st:.1f} ms stall)", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "PreGate Systems Evaluation: OLMoE-1B-7B on RTX 5080 (16 GB) + Ryzen 7 9800X3D (DDR5-6000)",
        fontsize=13.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    plt.close(fig)


def print_markdown_tables(data: dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("TABLE 1: 4-WAY ARCHITECTURAL ABLATION (K = 16 SLOTS/LAYER)")
    print("=" * 78)
    print("| Configuration | Peak VRAM (GiB) | Overall Decode Hit Rate (%) | Deep Layer L13-L15 Hit Rate (%) | Exposed PCIe Stall (ms/tok) | Throughput (tok/s) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    pretty_names = {
        "naive_sync": "Naive Sync Offload",
        "static_popularity": "Static Popularity Cache",
        "scout_only": "PreGate (ScoutNet Only)",
        "full_triple_ai": "PreGate (Full Triple-AI)",
    }
    for row in data["ablation_k16"]:
        print(
            f"| {pretty_names[row['mode']]} | "
            f"{row['peak_vram_reserved_gib']:.2f} | "
            f"{row['overall_decode_hit_rate_pct']:.2f}% | "
            f"{row['deep_l13_l15_hit_rate_pct']:.2f}% | "
            f"{row['exposed_pcie_stall_ms_per_tok']:.2f} | "
            f"{row['throughput_tok_s']:.2f} |"
        )

    print("\n" + "=" * 78)
    print("TABLE 2: VRAM-THROUGHPUT PARETO SWEEP (FULL TRIPLE-AI)")
    print("=" * 78)
    print("| Cache Slots / Layer (K) | Peak VRAM Alloc (GiB) | Peak VRAM Reserved (GiB) | Overall Decode Hit Rate (%) | Deep Layer L13-L15 Hit Rate (%) | Exposed PCIe Stall (ms/tok) | Throughput (tok/s) |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in data["pareto_sweep"]:
        print(
            f"| {row['k_slots']} | "
            f"{row['peak_vram_alloc_gib']:.2f} | "
            f"{row['peak_vram_reserved_gib']:.2f} | "
            f"{row['overall_decode_hit_rate_pct']:.2f}% | "
            f"{row['deep_l13_l15_hit_rate_pct']:.2f}% | "
            f"{row['exposed_pcie_stall_ms_per_tok']:.2f} | "
            f"{row['throughput_tok_s']:.2f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="PreGate Stage 4 Benchmark & Ablation Suite")
    parser.add_argument("--worker", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--k", type=int, default=16, help=argparse.SUPPRESS)
    parser.add_argument("--plot-only", action="store_true", help="Regenerate plot and print tables from existing benchmark_results.json")
    args = parser.parse_args()

    if args.plot_only:
        with open(RESULTS_JSON_PATH, "r", encoding="utf-8") as f:
            results_payload = json.load(f)
        generate_benchmark_plot(results_payload)
        print_markdown_tables(results_payload)
        print(f"\nSaved Plot : {os.path.abspath(PLOT_PATH)}")
        return

    if args.worker is not None:
        res = run_worker(args.worker, args.k)
        print("WORKER_JSON:" + json.dumps(res))
        return

    print("=" * 78)
    print("STAGE 4: PREGATE BENCHMARK SUITE (ABLATION + PARETO + PCIE TELEMETRY)")
    print("=" * 78)

    # 1. PCIe bandwidth benchmark
    pcie_bw = measure_pcie_bandwidth()
    print(f"PCIe Bandwidth Probe: {pcie_bw}")

    # 2. Warmed-up Unmodified VRAM Baseline (apples-to-apples speed & VRAM)
    baseline_res = spawn_worker("baseline_vram", 64)

    # 3. 4-Way Architectural Ablation at K = 16
    ablation_modes = ["naive_sync", "static_popularity", "scout_only", "full_triple_ai"]
    ablation_results = [spawn_worker(m, 16) for m in ablation_modes]

    # 4. Pareto Sweep across K = 8, 12, 16, 24 (reuse K=16 full_triple_ai from ablation)
    k16_full = next(r for r in ablation_results if r["mode"] == "full_triple_ai")
    pareto_results = [
        spawn_worker("full_triple_ai", 8),
        spawn_worker("full_triple_ai", 12),
        k16_full,
        spawn_worker("full_triple_ai", 24),
    ]

    results_payload = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            "pcie_gen_current": pcie_bw.get("pcie_gen_current"),
            "pcie_gen_max": pcie_bw.get("pcie_gen_max"),
            "pcie_width": pcie_bw.get("pcie_width"),
        },
        "pcie_bandwidth": pcie_bw,
        "baseline_unmodified": {
            "peak_vram_alloc_mb": baseline_res["peak_vram_alloc_mb"],
            "peak_vram_alloc_gib": baseline_res["peak_vram_alloc_gib"],
            "peak_vram_reserved_mb": baseline_res["peak_vram_reserved_mb"],
            "peak_vram_reserved_gib": baseline_res["peak_vram_reserved_gib"],
            "throughput_tok_s": baseline_res["throughput_tok_s"],
            "gen_elapsed_sec": baseline_res["gen_elapsed_sec"],
        },
        "ablation_k16": ablation_results,
        "pareto_sweep": pareto_results,
    }

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    generate_benchmark_plot(results_payload)
    print_markdown_tables(results_payload)
    print(f"\nSaved JSON : {os.path.abspath(RESULTS_JSON_PATH)}")
    print(f"Saved Plot : {os.path.abspath(PLOT_PATH)}")


if __name__ == "__main__":
    main()

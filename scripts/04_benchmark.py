"""
Stage 4: PreGate Multi-Cycle Quantitative Benchmark, Stock Comparison & Ablation Suite.

Runs isolated CUDA-process benchmarks across N independent cycles (default: 4) on:
  1. PCIe H2D Microbenchmark: Pageable vs. Page-Locked Pinned DDR5 transfer speed.
  2. Unmodified Stock OLMoE-1B-7B Resident Baseline (VRAM, TTFT, Decode Speed).
  3. 4-Way Architectural Ablation (K = 16 slots/layer):
       - Naive Sync Offload      (0% cache retention, synchronous demand fetch)
       - Static Popularity Cache (K=16 LRU seeded from dataset frequencies, no prefetch)
       - PreGate (ScoutNet Only) (K=16 async DMA prefetch at Layer 3, DriftGuard off)
       - PreGate (Full Triple-AI)(K=16 ScoutNet + Layer 11 DriftGuard + async DMA)
  4. VRAM-Throughput Pareto Sweep (Full Triple-AI across K = 8, 12, 16, 24 slots/layer).

Outputs:
  - results/benchmark_results.json (or benchmark_results_instruct.json)
  - assets/pregate_benchmark_results.png (or pregate_benchmark_results_instruct.png)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, StoppingCriteria, StoppingCriteriaList


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
ASSETS_DIR = os.path.join(REPO_ROOT, "assets")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)
ENGINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_async_engine.py")

PRETTY_NAMES = {
    "baseline_vram": "Stock OLMoE (Resident VRAM)*",
    "naive_sync": "Naive Sync Offload",
    "static_popularity": "Static Popularity Cache",
    "scout_only": "PreGate (ScoutNet Only)",
    "full_triple_ai": "PreGate (Full Triple-AI)",
}


def get_output_paths(model_key: str) -> tuple[str, str]:
    suffix = "" if model_key == "base" else f"_{model_key}"
    return (
        os.path.join(RESULTS_DIR, f"benchmark_results{suffix}.json"),
        os.path.join(ASSETS_DIR, f"pregate_benchmark_results{suffix}.png"),
    )


def load_engine_module():
    spec = importlib.util.spec_from_file_location("pregate_engine", ENGINE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pregate_engine"] = mod
    spec.loader.exec_module(mod)
    return mod


class TTFTTracker(StoppingCriteria):
    """Records exact Time-To-First-Token (ms) right as token 1 finishes without extra runs."""

    def __init__(self, prompt_len: int) -> None:
        self.prompt_len = prompt_len
        self.t_start = 0.0
        self.ttft_ms: float | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        if self.ttft_ms is None and input_ids.shape[1] > self.prompt_len:
            torch.cuda.synchronize()
            self.ttft_ms = (time.perf_counter() - self.t_start) * 1000.0
        return False


def measure_pcie_bandwidth() -> dict[str, float]:
    """
    Measure true H2D PCIe DMA throughput for 12 MiB (1 expert) and 192 MiB (16 experts)
    comparing normal pageable DDR5 RAM vs. page-locked pinned DDR5 RAM.
    """
    device = torch.device("cuda")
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
        total_bytes = int(torch.Size(shape).numel() * 2)
        for pinned in (False, True):
            host = torch.empty(shape, dtype=torch.bfloat16, pin_memory=pinned)
            host.zero_()
            dst = torch.empty(shape, dtype=torch.bfloat16, device=device)
            dst.copy_(host, non_blocking=pinned)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(iters):
                dst.copy_(host, non_blocking=pinned)
            if label == "burst_16_experts_192mib" and pinned:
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


def compute_static_popularity_seeds(dataset_path: str) -> dict[int, list[int]]:
    """Compute top-most-frequent expert IDs per offloaded layer from harvested dataset."""
    payload = torch.load(dataset_path, map_location="cpu", weights_only=True)
    Y = payload["Y"]  # [N, num_layers, 64]
    meta = payload.get("meta", {})
    target_layers = list(meta.get("target_layers", list(range(2, 2 + Y.shape[1]))))
    freq = Y.sum(dim=0)
    seeds: dict[int, list[int]] = {}
    for idx, l_idx in enumerate(target_layers):
        seeds[l_idx] = torch.argsort(freq[idx], descending=True).tolist()
    return seeds


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return round(vals[0], 2), 0.0
    return round(statistics.mean(vals), 2), round(statistics.stdev(vals), 2)


def _reset_vram_cache_to_seed(
    vram_cache: Any,
    pinned_pool: Any,
    coordinator: Any,
    offloaded_layers: list[int],
    k_slots: int,
    static_seeds: dict[int, list[int]] | None,
) -> None:
    """Restore identical cache residency before each cycle so multi-cycle runs stay fair."""
    for layer_idx in offloaded_layers:
        c = vram_cache.caches[layer_idx]
        c.reset()
        seed_ids = (
            static_seeds[layer_idx][:k_slots]
            if static_seeds is not None
            else list(range(min(k_slots, 64)))
        )
        vram_cache.prefetch_layer(layer_idx, seed_ids, pinned_pool, coordinator.prefetch_stream)
    torch.cuda.synchronize()


def _aggregate_cycles(mode: str, k_slots: int, load_sec: float, cycle_runs: list[dict[str, Any]]) -> dict[str, Any]:
    def ms_pair(key: str) -> tuple[float, float]:
        return _mean_std([float(r[key]) for r in cycle_runs])

    alloc_m, _ = ms_pair("peak_vram_alloc_gib")
    res_m, res_s = ms_pair("peak_vram_reserved_gib")
    alloc_mb_m, _ = ms_pair("peak_vram_alloc_mb")
    res_mb_m, _ = ms_pair("peak_vram_reserved_mb")
    tok_m, tok_s = ms_pair("throughput_tok_s")
    dec_tok_m, dec_tok_s = ms_pair("decode_tok_s")
    ttft_m, ttft_s = ms_pair("ttft_ms")
    elapsed_m, elapsed_s = ms_pair("gen_elapsed_sec")
    hit_m, hit_s = ms_pair("overall_decode_hit_rate_pct")
    early_m, _ = ms_pair("early_l4_l12_hit_rate_pct")
    deep_m, deep_s = ms_pair("deep_l13_l15_hit_rate_pct")
    prefill_m, _ = ms_pair("prefill_hit_rate_pct")
    stall_m, stall_s = ms_pair("exposed_pcie_stall_ms_per_tok")
    lat_m, lat_s = ms_pair("mean_latency_ms_per_tok")
    dma_tok_m, _ = ms_pair("async_dma_ms_per_tok")
    pred_m, _ = ms_pair("scout_drift_ms_per_tok")
    wait_m, _ = ms_pair("exposed_wait_ms")
    miss_dma_m, _ = ms_pair("exposed_miss_dma_ms")
    dma_tot_m, _ = ms_pair("total_async_dma_ms")

    # Average per-layer hit rates across cycles
    layers = list(cycle_runs[0]["per_layer_decode_hit_pct"].keys())
    per_layer_avg = {
        l: round(statistics.mean(float(r["per_layer_decode_hit_pct"][l]) for r in cycle_runs), 2)
        for l in layers
    }

    return {
        "mode": mode,
        "label": PRETTY_NAMES.get(mode, mode) if k_slots == 16 or mode == "baseline_vram" else f"{PRETTY_NAMES.get(mode, mode)} (K={k_slots})",
        "k_slots": k_slots,
        "num_cycles": len(cycle_runs),
        "model_load_sec": round(load_sec, 2),
        "peak_vram_alloc_mb": alloc_mb_m,
        "peak_vram_alloc_gib": alloc_m,
        "peak_vram_reserved_mb": res_mb_m,
        "peak_vram_reserved_gib": res_m,
        "peak_vram_reserved_std": res_s,
        "overall_decode_hit_rate_pct": hit_m,
        "overall_decode_hit_std": hit_s,
        "early_l4_l12_hit_rate_pct": early_m,
        "deep_l13_l15_hit_rate_pct": deep_m,
        "deep_l13_l15_hit_std": deep_s,
        "prefill_hit_rate_pct": prefill_m,
        "ttft_ms": ttft_m,
        "ttft_std": ttft_s,
        "decode_tok_s": dec_tok_m,
        "decode_tok_s_std": dec_tok_s,
        "exposed_wait_ms": wait_m,
        "exposed_miss_dma_ms": miss_dma_m,
        "exposed_pcie_stall_ms_total": round(wait_m + miss_dma_m, 2),
        "exposed_pcie_stall_ms_per_tok": stall_m,
        "exposed_pcie_stall_std": stall_s,
        "async_dma_ms_per_tok": dma_tok_m,
        "scout_drift_ms_per_tok": round(pred_m, 3),
        "mean_latency_ms_per_tok": lat_m,
        "mean_latency_std": lat_s,
        "total_async_dma_ms": dma_tot_m,
        "throughput_tok_s": tok_m,
        "throughput_std": tok_s,
        "gen_elapsed_sec": elapsed_m,
        "gen_elapsed_std": elapsed_s,
        "generated_tokens": cycle_runs[0]["generated_tokens"],
        "matched_tokens": cycle_runs[0]["matched_tokens"],
        "drift_checks": cycle_runs[0]["drift_checks"],
        "drift_triggers": cycle_runs[0]["drift_triggers"],
        "per_layer_decode_hit_pct": per_layer_avg,
        "per_cycle_runs": cycle_runs,
    }


def run_worker(mode: str, k_slots: int, model_key: str, cycles: int) -> dict[str, Any]:
    """
    Execute N independent cycles for one benchmark configuration inside its own CUDA process.
    """
    eng = load_engine_module()
    eng.configure_model_variant(model_key)
    device = torch.device("cuda")
    tokenizer = eng.load_pretrained_fast(AutoTokenizer, eng.MODEL_ID)

    if mode == "baseline_vram":
        from transformers import AutoModelForCausalLM

        t_load0 = time.perf_counter()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_model = eng.load_pretrained_fast(
            AutoModelForCausalLM,
            eng.MODEL_ID,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        base_model.eval()
        load_sec = time.perf_counter() - t_load0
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

        cycle_runs: list[dict[str, Any]] = []
        for c_idx in range(cycles):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            gen_toks = 0
            decode_toks_only = 0
            decode_sec_only = 0.0
            ttfts: list[float] = []

            t0 = time.perf_counter()
            with torch.inference_mode():
                for prompt in eng.TEST_PROMPTS:
                    enc = tokenizer(prompt, return_tensors="pt")
                    plen = int(enc["input_ids"].shape[1])
                    tracker = TTFTTracker(plen)
                    torch.cuda.synchronize()
                    tp0 = time.perf_counter()
                    tracker.t_start = tp0
                    g = base_model.generate(
                        input_ids=enc["input_ids"].to(embed_dev),
                        attention_mask=enc["attention_mask"].to(embed_dev),
                        max_new_tokens=eng.MAX_NEW_TOKENS,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                        stopping_criteria=StoppingCriteriaList([tracker]),
                    )
                    torch.cuda.synchronize()
                    tp_end = time.perf_counter()
                    ntok = int(g.shape[1] - plen)
                    gen_toks += ntok
                    if tracker.ttft_ms is not None and ntok > 1:
                        ttfts.append(tracker.ttft_ms)
                        decode_toks_only += ntok - 1
                        decode_sec_only += (tp_end - tp0) - (tracker.ttft_ms / 1000.0)
            dt = time.perf_counter() - t0
            alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
            res_mb = torch.cuda.max_memory_reserved() / (1024**2)
            cycle_runs.append({
                "cycle": c_idx + 1,
                "peak_vram_alloc_mb": round(alloc_mb, 2),
                "peak_vram_alloc_gib": round(alloc_mb / 1024.0, 2),
                "peak_vram_reserved_mb": round(res_mb, 2),
                "peak_vram_reserved_gib": round(res_mb / 1024.0, 2),
                "overall_decode_hit_rate_pct": 100.0,
                "early_l4_l12_hit_rate_pct": 100.0,
                "deep_l13_l15_hit_rate_pct": 100.0,
                "prefill_hit_rate_pct": 100.0,
                "ttft_ms": round(statistics.mean(ttfts), 2) if ttfts else 0.0,
                "decode_tok_s": round(decode_toks_only / max(decode_sec_only, 1e-6), 2),
                "exposed_wait_ms": 0.0,
                "exposed_miss_dma_ms": 0.0,
                "exposed_pcie_stall_ms_per_tok": 0.0,
                "async_dma_ms_per_tok": 0.0,
                "scout_drift_ms_per_tok": 0.0,
                "mean_latency_ms_per_tok": round((dt * 1000.0) / max(1, gen_toks), 2),
                "total_async_dma_ms": 0.0,
                "throughput_tok_s": round(gen_toks / dt, 2),
                "gen_elapsed_sec": round(dt, 2),
                "generated_tokens": gen_toks,
                "matched_tokens": gen_toks,
                "drift_checks": 0,
                "drift_triggers": 0,
                "per_layer_decode_hit_pct": {f"L{l}": 100.0 for l in eng.OFFLOADED_LAYERS},
            })
        return _aggregate_cycles("baseline_vram", 64, load_sec, cycle_runs)

    drift_ckpt = torch.load(eng.DRIFT_CKPT_PATH, map_location="cpu", weights_only=True)
    baseline_refs = torch.load(eng.BASELINE_REF_PATH, map_location="cpu", weights_only=True)

    enable_scout = mode in ("scout_only", "full_triple_ai")
    enable_drift = mode == "full_triple_ai"
    stateless_naive = mode == "naive_sync"
    static_seeds = compute_static_popularity_seeds(eng.DATASET_PATH) if mode == "static_popularity" else None

    t_load0 = time.perf_counter()
    model, coordinator, pinned_pool, vram_cache, hook_handles = eng.build_pregate_engine(
        drift_ckpt=drift_ckpt,
        device=device,
        cache_slots=k_slots,
        enable_scout=enable_scout,
        enable_drift_guard=enable_drift,
        stateless_naive=stateless_naive,
        static_seed_experts=static_seeds,
    )
    load_sec = time.perf_counter() - t_load0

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

    cycle_runs = []
    for c_idx in range(cycles):
        _reset_vram_cache_to_seed(
            vram_cache, pinned_pool, coordinator, eng.OFFLOADED_LAYERS, k_slots, static_seeds
        )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        coordinator.telemetry = eng.RuntimeTelemetry()

        generated_tokens = 0
        matched_tokens = 0
        decode_toks_only = 0
        decode_sec_only = 0.0
        ttfts = []

        t_gen0 = time.perf_counter()
        with torch.inference_mode():
            for i, prompt in enumerate(eng.TEST_PROMPTS):
                enc = tokenizer(prompt, return_tensors="pt")
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)
                plen = int(input_ids.shape[1])
                tracker = TTFTTracker(plen)
                torch.cuda.synchronize()
                tp0 = time.perf_counter()
                tracker.t_start = tp0
                gen = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=eng.MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    stopping_criteria=StoppingCriteriaList([tracker]),
                )
                torch.cuda.synchronize()
                tp_end = time.perf_counter()

                new_toks = gen[0, plen:].cpu()
                ntok = int(new_toks.numel())
                generated_tokens += ntok
                ref_toks = baseline_refs["outputs"][i]["new_tokens"]
                n_cmp = min(ntok, int(ref_toks.numel()))
                matched_tokens += int((new_toks[:n_cmp] == ref_toks[:n_cmp]).sum().item())
                if tracker.ttft_ms is not None and ntok > 1:
                    ttfts.append(tracker.ttft_ms)
                    decode_toks_only += ntok - 1
                    decode_sec_only += (tp_end - tp0) - (tracker.ttft_ms / 1000.0)

        coordinator.telemetry.finalize_cuda_timings()
        gen_elapsed_sec = time.perf_counter() - t_gen0

        tel = coordinator.telemetry
        peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
        peak_res_mb = torch.cuda.max_memory_reserved() / (1024**2)

        decode_hit_pct = 100.0 * tel.decode_expert_hits / max(1, tel.decode_expert_lookups)
        target_layers = coordinator.target_layers
        deep_layers = [l for l in target_layers if l >= 13]
        early_layers = [l for l in target_layers if l < 13]
        deep_hits = sum(tel.per_layer_decode_hits[l] for l in deep_layers)
        deep_lookups = sum(tel.per_layer_decode_lookups[l] for l in deep_layers)
        deep_hit_pct = 100.0 * deep_hits / max(1, deep_lookups)
        early_hits = sum(tel.per_layer_decode_hits[l] for l in early_layers)
        early_lookups = sum(tel.per_layer_decode_lookups[l] for l in early_layers)
        early_hit_pct = 100.0 * early_hits / max(1, early_lookups)

        total_exposed_stall_ms = tel.total_exposed_wait_ms + tel.total_exposed_miss_dma_ms
        decode_steps = max(1, tel.decode_expert_lookups // (len(target_layers) * 8))
        exposed_stall_ms_per_tok = total_exposed_stall_ms / decode_steps
        scout_drift_ms_per_tok = (
            tel.total_scout_ms + getattr(tel, "total_mid_ms", 0.0) + tel.total_drift_ms
        ) / max(1, tel.scout_invocations)
        async_dma_ms_per_tok = tel.total_dma_ms / max(1, decode_steps)
        mean_latency_ms_per_tok = (gen_elapsed_sec * 1000.0) / max(1, generated_tokens)
        throughput_tok_s = generated_tokens / gen_elapsed_sec

        per_layer_hit_pct = {
            f"L{l}": round(100.0 * tel.per_layer_decode_hits[l] / max(1, tel.per_layer_decode_lookups[l]), 2)
            for l in target_layers
        }

        cycle_runs.append({
            "cycle": c_idx + 1,
            "peak_vram_alloc_mb": round(peak_alloc_mb, 2),
            "peak_vram_alloc_gib": round(peak_alloc_mb / 1024.0, 2),
            "peak_vram_reserved_mb": round(peak_res_mb, 2),
            "peak_vram_reserved_gib": round(peak_res_mb / 1024.0, 2),
            "overall_decode_hit_rate_pct": round(decode_hit_pct, 2),
            "early_l4_l12_hit_rate_pct": round(early_hit_pct, 2),
            "deep_l13_l15_hit_rate_pct": round(deep_hit_pct, 2),
            "prefill_hit_rate_pct": round(100.0 * tel.prefill_expert_hits / max(1, tel.prefill_expert_lookups), 2),
            "ttft_ms": round(statistics.mean(ttfts), 2) if ttfts else 0.0,
            "decode_tok_s": round(decode_toks_only / max(decode_sec_only, 1e-6), 2),
            "exposed_wait_ms": round(tel.total_exposed_wait_ms, 2),
            "exposed_miss_dma_ms": round(tel.total_exposed_miss_dma_ms, 2),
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
        })

    for h in hook_handles:
        h.remove()

    return _aggregate_cycles(mode, k_slots, load_sec, cycle_runs)


def spawn_worker(mode: str, k_slots: int, model_key: str, cycles: int) -> dict[str, Any]:
    """Run one benchmark configuration in an isolated subprocess and parse its JSON result."""
    print(f"\n>>> Benchmarking model='{model_key}', mode='{mode}', K={k_slots}, cycles={cycles}...")
    last_err = ""
    for _ in range(2):
        proc = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--worker",
                mode,
                "--k",
                str(k_slots),
                "--model",
                model_key,
                "--cycles",
                str(cycles),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.startswith("WORKER_JSON:"):
                    res = json.loads(line[len("WORKER_JSON:") :])
                    print(
                        f"    VRAM={res['peak_vram_reserved_gib']:.2f} GiB | "
                        f"TTFT={res['ttft_ms']:.1f}±{res['ttft_std']:.1f} ms | "
                        f"Decode={res['decode_tok_s']:.2f}±{res['decode_tok_s_std']:.2f} tok/s | "
                        f"Overall={res['throughput_tok_s']:.2f}±{res['throughput_std']:.2f} tok/s | "
                        f"Hit={res['overall_decode_hit_rate_pct']:.2f}% (L13-15={res['deep_l13_l15_hit_rate_pct']:.2f}%) | "
                        f"Stall={res['exposed_pcie_stall_ms_per_tok']:.2f} ms/tok"
                    )
                    time.sleep(2.0)
                    return res
        last_err = f"returncode={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        time.sleep(4.0)
    raise RuntimeError(f"Worker {mode} K={k_slots} failed after retries:\n{last_err}")


def generate_benchmark_plot(data: dict[str, Any], plot_path: str) -> None:
    """Create a 2x2 MLSys-style summary visualization with multi-cycle error bars."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=160)

    ablation = data["ablation_k16"]
    pareto = data["pareto_sweep"]
    base = data["baseline_unmodified"]
    base_res_gib = base["peak_vram_reserved_gib"]
    base_tok_s = base["throughput_tok_s"]
    cycles = data.get("cycles", 1)

    labels_short = ["Naive Sync\nOffload", "Static\nPopularity", "PreGate\n(ScoutNet)", "PreGate\n(Full Triple-AI)"]
    colors_ab = ["#7f7f7f", "#d95f02", "#2b8cbe", "#1b9e77"]

    # Panel A: 4-Way Throughput + Multi-Cycle Std Error Bars
    ax = axes[0, 0]
    x = list(range(len(ablation)))
    tok_vals = [r["throughput_tok_s"] for r in ablation]
    tok_errs = [r.get("throughput_std", 0.0) for r in ablation]
    stall_vals = [r["exposed_pcie_stall_ms_per_tok"] for r in ablation]

    bars = ax.bar(
        x,
        tok_vals,
        yerr=tok_errs,
        capsize=4,
        width=0.52,
        color=colors_ab,
        edgecolor="#222222",
        linewidth=0.7,
        zorder=3,
    )
    ax.axhline(base_tok_s, color="#333333", linestyle="--", linewidth=1.2, label=f"Stock Resident Baseline ({base_tok_s:.1f} tok/s)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, fontsize=9.5)
    ax.set_ylabel("End-to-End Throughput (tok/s)", fontsize=10.5, fontweight="bold")
    ax.set_title(f"A. 4-Way Ablation (K=16, {cycles}-Cycle Mean ± Std)", fontsize=11.5, fontweight="bold")
    ax.set_ylim(0, max(max(tok_vals), base_tok_s) * 1.25)
    for b, tv, err, sv in zip(bars, tok_vals, tok_errs, stall_vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            tv + err + 1.0,
            f"{tv:.1f} tok/s\n({sv:.1f} ms/tok stall)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel B: Layer-by-Layer Decode Cache Hit Rate (dynamic offloaded range, e.g. L2..L15)
    ax = axes[0, 1]
    layers = sorted(int(k[1:]) for k in ablation[0]["per_layer_decode_hit_pct"].keys())
    static_row = next(r for r in ablation if r["mode"] == "static_popularity")
    scout_row = next(r for r in ablation if r["mode"] == "scout_only")
    full_row = next(r for r in ablation if r["mode"] == "full_triple_ai")

    s_vals = [static_row["per_layer_decode_hit_pct"][f"L{l}"] for l in layers]
    c_vals = [scout_row["per_layer_decode_hit_pct"][f"L{l}"] for l in layers]
    f_vals = [full_row["per_layer_decode_hit_pct"][f"L{l}"] for l in layers]

    ax.plot(layers, s_vals, marker="^", linewidth=2.0, color="#d95f02", label=f"Static Popularity ({static_row['overall_decode_hit_rate_pct']:.1f}% avg)")
    ax.plot(layers, c_vals, marker="s", linewidth=2.0, color="#2b8cbe", label=f"PreGate ScoutNet ({scout_row['overall_decode_hit_rate_pct']:.1f}% avg)")
    ax.plot(layers, f_vals, marker="o", linewidth=2.4, color="#1b9e77", label=f"PreGate 3-Stage Cascade ({full_row['overall_decode_hit_rate_pct']:.1f}% avg)")
    if 8 in layers:
        ax.axvspan(7.6, 12.4, color="#8dd3c7", alpha=0.14, label="MidGuard Zone (L8-L12)")
    ax.axvspan(12.6, layers[-1] + 0.4, color="#fdb462", alpha=0.18, label="DriftGuard Zone (L13-L15)")
    ax.set_xticks(layers)
    ax.set_xlabel("OLMoE Layer Index", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Decode Cache Hit Rate (%)", fontsize=10.5, fontweight="bold")
    ax.set_title(f"B. Layer-by-Layer Cache Hit Rate (L{layers[0]} -> L{layers[-1]})", fontsize=11.5, fontweight="bold")
    min_y = min(min(s_vals), min(c_vals), min(f_vals))
    ax.set_ylim(max(20.0, min_y - 16.0), 100.0)
    ax.legend(loc="lower right", fontsize=8.0, ncol=1, framealpha=0.92)

    # Panel C: VRAM-Throughput Pareto Sweep (K=8, 12, 16, 24) vs Stock Baseline
    ax = axes[1, 0]
    vram_gib = [r["peak_vram_reserved_gib"] for r in pareto]
    p_tok = [r["throughput_tok_s"] for r in pareto]
    p_err = [r.get("throughput_std", 0.0) for r in pareto]
    p_hits = [r["overall_decode_hit_rate_pct"] for r in pareto]
    k_vals = [r["k_slots"] for r in pareto]

    ax.errorbar(vram_gib, p_tok, yerr=p_err, fmt="-o", markersize=8, linewidth=2.4, capsize=4, color="#1b9e77", label="PreGate Pareto Frontier", zorder=4)
    ax.axvline(base_res_gib, color="#d62728", linestyle="--", linewidth=1.4, label=f"Stock OLMoE ({base_res_gib:.2f} GiB)")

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
    ax.set_ylabel("End-to-End Throughput (tok/s)", fontsize=10.5, fontweight="bold")
    ax.set_title(f"C. VRAM vs. Throughput Pareto Sweep (K=8..24, {cycles} Cycles)", fontsize=11.5, fontweight="bold")
    ax.set_xlim(min(vram_gib) - 1.3, base_res_gib + 1.1)
    ax.set_ylim(min(p_tok) - 4.3, max(p_tok) + 4.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.62, 0.05), fontsize=9, framealpha=0.95)

    # Panel D: Per-Token Latency Breakdown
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

    model_label = data.get("model_id", "OLMoE-1B-7B")
    fig.suptitle(
        f"PreGate {cycles}-Cycle Evaluation ({model_label}): RTX 5080 (16 GB) + Ryzen 7 9800X3D",
        fontsize=13.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close(fig)


def print_markdown_tables(data: dict[str, Any]) -> None:
    cycles = data.get("cycles", 1)
    base = data["baseline_unmodified"]
    print("\n" + "=" * 78)
    print(f"TABLE 1: STOCK BASELINE & 4-WAY ABLATION (K = 16 SLOTS/LAYER, {cycles} CYCLES)")
    print("=" * 78)
    print("| Configuration | Peak VRAM (GiB) | TTFT (ms) | Decode Hit (%) | L13-15 Hit (%) | PCIe Stall (ms/tok) | Decode Speed (tok/s) | Overall Speed (tok/s) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(
        f"| Stock OLMoE (Resident VRAM)* | "
        f"{base['peak_vram_reserved_gib']:.2f} | "
        f"{base.get('ttft_ms', 0):.1f} ± {base.get('ttft_std', 0):.1f} | "
        f"100% resident | 100% resident | 0.00 | "
        f"{base.get('decode_tok_s', base['throughput_tok_s']):.2f} ± {base.get('decode_tok_s_std', 0):.2f} | "
        f"{base['throughput_tok_s']:.2f} ± {base.get('throughput_std', 0):.2f} |"
    )
    for row in data["ablation_k16"]:
        print(
            f"| {row['label']} | "
            f"{row['peak_vram_reserved_gib']:.2f} | "
            f"{row.get('ttft_ms', 0):.1f} ± {row.get('ttft_std', 0):.1f} | "
            f"{row['overall_decode_hit_rate_pct']:.2f}% | "
            f"{row['deep_l13_l15_hit_rate_pct']:.2f}% | "
            f"{row['exposed_pcie_stall_ms_per_tok']:.2f} | "
            f"{row.get('decode_tok_s', row['throughput_tok_s']):.2f} ± {row.get('decode_tok_s_std', 0):.2f} | "
            f"{row['throughput_tok_s']:.2f} ± {row.get('throughput_std', 0):.2f} |"
        )

    print("\n" + "=" * 78)
    print(f"TABLE 2: VRAM-THROUGHPUT PARETO SWEEP (FULL TRIPLE-AI, {cycles} CYCLES)")
    print("=" * 78)
    print("| K Slots | VRAM Alloc (GiB) | VRAM Reserved (GiB) | TTFT (ms) | Decode Hit (%) | L13-15 Hit (%) | PCIe Stall (ms/tok) | Overall Speed (tok/s) |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in data["pareto_sweep"]:
        print(
            f"| {row['k_slots']} | "
            f"{row['peak_vram_alloc_gib']:.2f} | "
            f"{row['peak_vram_reserved_gib']:.2f} | "
            f"{row.get('ttft_ms', 0):.1f} ± {row.get('ttft_std', 0):.1f} | "
            f"{row['overall_decode_hit_rate_pct']:.2f}% | "
            f"{row['deep_l13_l15_hit_rate_pct']:.2f}% | "
            f"{row['exposed_pcie_stall_ms_per_tok']:.2f} | "
            f"{row['throughput_tok_s']:.2f} ± {row.get('throughput_std', 0):.2f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="PreGate Stage 4 Multi-Cycle Benchmark & Ablation Suite")
    parser.add_argument("--model", type=str, default="base", choices=["base", "instruct"], help="Model variant to benchmark")
    parser.add_argument("--cycles", type=int, default=4, help="Number of measurement cycles per configuration")
    parser.add_argument("--worker", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--k", type=int, default=16, help=argparse.SUPPRESS)
    parser.add_argument("--plot-only", action="store_true", help="Regenerate plot and print tables from existing JSON")
    args = parser.parse_args()

    json_path, plot_path = get_output_paths(args.model)

    if args.plot_only:
        with open(json_path, "r", encoding="utf-8") as f:
            results_payload = json.load(f)
        generate_benchmark_plot(results_payload, plot_path)
        print_markdown_tables(results_payload)
        print(f"\nSaved Plot : {os.path.abspath(plot_path)}")
        return

    if args.worker is not None:
        res = run_worker(args.worker, args.k, model_key=args.model, cycles=args.cycles)
        print("WORKER_JSON:" + json.dumps(res))
        return

    eng = load_engine_module()
    model_id = eng.configure_model_variant(args.model)

    print("=" * 78)
    print(f"STAGE 4: PREGATE BENCHMARK SUITE (model={model_id}, cycles={args.cycles})")
    print("=" * 78)

    pcie_bw = measure_pcie_bandwidth()
    print(f"PCIe Bandwidth Probe: {pcie_bw}")

    baseline_res = spawn_worker("baseline_vram", 64, model_key=args.model, cycles=args.cycles)

    ablation_modes = ["naive_sync", "static_popularity", "scout_only", "full_triple_ai"]
    ablation_results = [spawn_worker(m, 16, model_key=args.model, cycles=args.cycles) for m in ablation_modes]

    k16_full = next(r for r in ablation_results if r["mode"] == "full_triple_ai")
    pareto_results = [
        spawn_worker("full_triple_ai", 8, model_key=args.model, cycles=args.cycles),
        spawn_worker("full_triple_ai", 12, model_key=args.model, cycles=args.cycles),
        k16_full,
        spawn_worker("full_triple_ai", 24, model_key=args.model, cycles=args.cycles),
    ]

    results_payload = {
        "model_key": args.model,
        "model_id": model_id,
        "cycles": args.cycles,
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            "pcie_gen_current": pcie_bw.get("pcie_gen_current"),
            "pcie_gen_max": pcie_bw.get("pcie_gen_max"),
            "pcie_width": pcie_bw.get("pcie_width"),
        },
        "pcie_bandwidth": pcie_bw,
        "baseline_unmodified": baseline_res,
        "ablation_k16": ablation_results,
        "pareto_sweep": pareto_results,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    generate_benchmark_plot(results_payload, plot_path)
    print_markdown_tables(results_payload)
    print(f"\nSaved JSON : {os.path.abspath(json_path)}")
    print(f"Saved Plot : {os.path.abspath(plot_path)}")


if __name__ == "__main__":
    main()

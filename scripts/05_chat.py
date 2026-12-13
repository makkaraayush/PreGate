"""
Stage 5: Interactive PreGate Chat CLI & Regular-vs-PreGate Comparison Runner.

Modes:
  1. Interactive Chat (default):
       python scripts/05_chat.py [--k 16] [--temp 0.0] [--max-new-tokens 160] [--raw]
     Streams OLMoE-1B-7B generation token-by-token through PreGate and displays
     VRAM, pinned DDR5 RAM, cache hit rates, PCIe DMA overlap, ScoutNet/DriftGuard
     triggers, and activated expert IDs after every response.

  2. Side-by-Side Comparison (isolated subprocesses, safe for 16 GB VRAM):
       python scripts/05_chat.py --compare [--prompt "..."] [--k 16] [--max-new-tokens 96]
     Runs both Unmodified Resident OLMoE-1B-7B (~14.41 GiB) and PreGate (~5.32 GiB)
     sequentially in clean worker processes and prints output parity + resource tables.
"""

from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from ctypes import wintypes
from datetime import datetime
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_async_engine.py")


def load_engine_module():
    spec = importlib.util.spec_from_file_location("pregate_engine", ENGINE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pregate_engine"] = mod
    spec.loader.exec_module(mod)
    return mod


# ==============================================================================
# Process & System Memory Helpers (Zero External Dependencies)
# ==============================================================================

class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def get_host_memory_gib() -> dict[str, float]:
    """Return process RSS, private commit, and total/available host RAM in GiB."""
    if os.name == "nt":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
            wintypes.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
        k32.GlobalMemoryStatusEx.restype = wintypes.BOOL

        pmc = _PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
        proc = k32.GetCurrentProcess()
        k32.K32GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb)

        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        k32.GlobalMemoryStatusEx(ctypes.byref(ms))

        return {
            "proc_rss_gib": pmc.WorkingSetSize / (1024**3),
            "proc_commit_gib": pmc.PrivateUsage / (1024**3),
            "sys_ram_used_gib": (ms.ullTotalPhys - ms.ullAvailPhys) / (1024**3),
            "sys_ram_total_gib": ms.ullTotalPhys / (1024**3),
        }

    rss_kb = 0
    if os.path.exists("/proc/self/status"):
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                    break
    return {
        "proc_rss_gib": rss_kb / (1024**2),
        "proc_commit_gib": rss_kb / (1024**2),
        "sys_ram_used_gib": 0.0,
        "sys_ram_total_gib": 0.0,
    }


# ==============================================================================
# Conversation Formatting, Stop Sequences & Expert Activation Hooks
# ==============================================================================

STOP_MARKERS = [
    "\nUser",
    "\nHuman",
    "\nAssistant",
    "\nQuestion:",
    "\nLeave a Comment",
    "\nRelated:",
    "\nRead more:",
]

DETAIL_KEYWORDS = (
    "detail",
    "detailed",
    "paragraph",
    "full",
    "step by step",
    "code",
    "write a function",
    "write a script",
    "implement",
    "compare",
    "list ",
    "explain how",
)

DEFAULT_SYSTEM_PREAMBLE = (
    "Below is an accurate Q&A conversation between a User and a local AI Assistant. "
    "The Assistant gives concise 1-2 sentence replies for simple prompts, and detailed answers when asked.\n\n"
    "User: What is the capital of Japan?\n"
    "Assistant: The capital of Japan is Tokyo.\n\n"
    "User: What temperature does water boil at?\n"
    "Assistant: At standard sea-level atmospheric pressure, water boils at 100 degrees Celsius (212 degrees Fahrenheit).\n\n"
    "User: Explain in detail how RAM works in a computer.\n"
    "Assistant: Random Access Memory (RAM) is high-speed volatile system memory connected directly to the CPU's memory controller. "
    "Active programs and working data sit in DRAM cells so the processor can read or write any address in tens of nanoseconds rather than waiting milliseconds for SSD or disk storage. "
    "Because DRAM loses its state without power, long-term files are persisted on non-volatile drives.\n\n"
)


def wants_detailed_reply(user_msg: str) -> bool:
    low = user_msg.lower()
    return any(kw in low for kw in DETAIL_KEYWORDS)


def resolve_model_choice(choice: str, eng_mod: Any) -> str:
    """Resolve 'auto', 'base', or 'instruct' to a configured model variant."""
    key = choice.lower()
    if key == "auto":
        instruct_drift = os.path.join(eng_mod.REPO_ROOT, "checkpoints", "instruct", "drift_guard.pt")
        instruct_scout = os.path.join(eng_mod.REPO_ROOT, "checkpoints", "instruct", "scout_net.pt")
        if os.path.exists(instruct_drift) and os.path.exists(instruct_scout):
            key = "instruct"
        else:
            key = "base"
    eng_mod.configure_model_variant(key)
    return key


def format_chat_prompt(
    history: list[tuple[str, str]],
    user_msg: str,
    raw_mode: bool,
    tokenizer: Any = None,
    model_key: str = "base",
    max_prompt_tokens: int = 1800,
) -> str:
    if raw_mode:
        return user_msg
    now_str = datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")
    if model_key == "instruct" and tokenizer is not None and getattr(tokenizer, "chat_template", None):
        sys_msg = {
            "role": "system",
            "content": (
                f"Current local date and time: {now_str}. "
                "You are a helpful, accurate AI assistant. "
                "Give direct, concise answers for simple facts, check step-by-step math carefully, "
                "and follow any user formatting or persona constraints strictly."
            ),
        }
        # Trim oldest turns so total prompt stays <= max_prompt_tokens (well inside 4096 RoPE limit)
        selected: list[tuple[str, str]] = []
        for u, a in reversed(history[-6:]):
            candidate = [(u, a)] + selected
            msgs = [sys_msg]
            for hu, ha in candidate:
                msgs.append({"role": "user", "content": hu})
                msgs.append({"role": "assistant", "content": ha})
            msgs.append({"role": "user", "content": user_msg})
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if len(tokenizer.encode(rendered, add_special_tokens=False)) <= max_prompt_tokens:
                selected = candidate
            else:
                break
        final_msgs = [sys_msg]
        for hu, ha in selected:
            final_msgs.append({"role": "user", "content": hu})
            final_msgs.append({"role": "assistant", "content": ha})
        final_msgs.append({"role": "user", "content": user_msg})
        return tokenizer.apply_chat_template(final_msgs, tokenize=False, add_generation_prompt=True)

    parts = [
        f"Context: Today is {now_str}. Your name is PreGate Assistant (powered by OLMoE-1B-7B).\n"
        + DEFAULT_SYSTEM_PREAMBLE
    ]
    for u, a in history[-2:]:
        clean_a = a.strip().replace("\n\n", " ")
        parts.append(f"User: {u}\nAssistant: {clean_a}\n\n")
    parts.append(f"User: {user_msg}\nAssistant:")
    return "".join(parts)


class TailStopCriteria(StoppingCriteria):
    """Stops generation cleanly on speaker turns, whitespace sinks, or blank lines when concise."""

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        prompt_len: int,
        stop_markers: list[str],
        stop_on_blank_line: bool = True,
        min_tokens_for_blank_stop: int = 8,
    ) -> None:
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.stop_markers = stop_markers
        self.stop_on_blank_line = stop_on_blank_line
        self.min_tokens_for_blank_stop = min_tokens_for_blank_stop
        self.matched_marker: str | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        gen_ids = input_ids[0, self.prompt_len :]
        if gen_ids.numel() < 3:
            return False
        tail_text = self.tokenizer.decode(gen_ids[-16:], skip_special_tokens=True)
        # Always halt degenerate newline flooding ("\n\n\n\n") in any mode
        if "\n\n\n\n" in tail_text:
            self.matched_marker = "\n\n\n\n"
            return True
        for marker in self.stop_markers:
            if marker in tail_text:
                self.matched_marker = marker
                return True
        if self.stop_on_blank_line and gen_ids.numel() >= self.min_tokens_for_blank_stop:
            if "\n\n" in tail_text:
                self.matched_marker = "\n\n"
                return True
        return False


class ExpertActivityTracker:
    """Non-intrusive router hook tracking decode expert activations per layer (L0..L15)."""

    def __init__(self) -> None:
        self.per_layer_counts: dict[int, Counter[int]] = {l: Counter() for l in range(16)}
        self.decode_steps_recorded: int = 0
        self.handles: list[Any] = []

    def reset(self) -> None:
        for c in self.per_layer_counts.values():
            c.clear()
        self.decode_steps_recorded = 0

    def attach(self, model: AutoModelForCausalLM) -> None:
        for layer_idx, layer in enumerate(model.model.layers):
            def _make_hook(lidx: int):
                def _hook(_mod, _inp, out):
                    # OlmoeTopKRouter returns (router_logits, router_scores, router_indices)
                    if not isinstance(out, tuple) or len(out) < 3:
                        return
                    router_indices = out[2]
                    if router_indices.shape[0] == 1:
                        eids = router_indices[0].tolist()
                        self.per_layer_counts[lidx].update(eids)
                        if lidx == 0:
                            self.decode_steps_recorded += 1
                return _hook
            self.handles.append(layer.mlp.gate.register_forward_hook(_make_hook(layer_idx)))

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


# ==============================================================================
# Telemetry & Expert Display
# ==============================================================================

def summarize_turn_telemetry(
    coordinator: Any,
    vram_cache: Any,
    pinned_pool: Any,
    tracker: ExpertActivityTracker,
    gen_tokens: int,
    elapsed_sec: float,
    offloaded_layers: list[int],
) -> dict[str, Any]:
    tel = coordinator.telemetry
    tel.finalize_cuda_timings()

    host_mem = get_host_memory_gib()
    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    alloc_gib = torch.cuda.memory_allocated() / (1024**3)
    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024**3)
    peak_res_gib = torch.cuda.max_memory_reserved() / (1024**3)

    hit_rate = 100.0 * tel.decode_expert_hits / max(1, tel.decode_expert_lookups)
    deep_layers = [l for l in offloaded_layers if l >= 13]
    l13_hits = sum(tel.per_layer_decode_hits[l] for l in deep_layers)
    l13_lookups = sum(tel.per_layer_decode_lookups[l] for l in deep_layers)
    deep_hit = 100.0 * l13_hits / max(1, l13_lookups)

    tok_s = gen_tokens / max(elapsed_sec, 1e-6)
    exposed_stall_tok = (tel.total_exposed_wait_ms + tel.total_exposed_miss_dma_ms) / max(1, gen_tokens)
    pred_ms_tok = (tel.total_scout_ms + getattr(tel, "total_mid_ms", 0.0) + tel.total_drift_ms) / max(1, tel.scout_invocations)

    layer_stats = {}
    overall_offloaded_counts: Counter[int] = Counter()
    for l in offloaded_layers:
        l_lookups = tel.per_layer_decode_lookups[l]
        l_hits = tel.per_layer_decode_hits[l]
        l_rate = 100.0 * l_hits / max(1, l_lookups)
        counts = tracker.per_layer_counts[l]
        overall_offloaded_counts.update(counts)
        layer_stats[l] = {
            "hit_rate_pct": l_rate,
            "hits": l_hits,
            "lookups": l_lookups,
            "unique_experts": len(counts),
            "top_experts": counts.most_common(5),
            "cached_slots": sorted(vram_cache.caches[l].expert_to_slot.keys()),
        }

    return {
        "gen_tokens": gen_tokens,
        "elapsed_sec": elapsed_sec,
        "tok_s": tok_s,
        "alloc_gib": alloc_gib,
        "peak_alloc_gib": peak_alloc_gib,
        "peak_res_gib": peak_res_gib,
        "total_vram_gib": total_vram_gib,
        "vram_headroom_gib": total_vram_gib - peak_res_gib,
        "pinned_pool_gib": pinned_pool.total_bytes / (1024**3),
        "proc_rss_gib": host_mem["proc_rss_gib"],
        "proc_commit_gib": host_mem["proc_commit_gib"],
        "sys_ram_used_gib": host_mem["sys_ram_used_gib"],
        "sys_ram_total_gib": host_mem["sys_ram_total_gib"],
        "decode_hit_rate_pct": hit_rate,
        "decode_hits": tel.decode_expert_hits,
        "decode_lookups": tel.decode_expert_lookups,
        "deep_hit_rate_pct": deep_hit,
        "scout_invocations": tel.scout_invocations,
        "mid_checks": getattr(tel, "mid_checks", 0),
        "mid_triggers": getattr(tel, "mid_triggers", 0),
        "drift_checks": tel.drift_checks,
        "drift_triggers": tel.drift_triggers,
        "prefetched_copies": tel.prefetched_experts_copied,
        "mid_patch_copies": getattr(tel, "mid_patch_copies", 0),
        "drift_patch_copies": tel.drift_patch_copies,
        "demand_miss_copies": tel.demand_miss_copies,
        "total_dma_ms": tel.total_dma_ms,
        "exposed_wait_ms": tel.total_exposed_wait_ms,
        "exposed_miss_dma_ms": tel.total_exposed_miss_dma_ms,
        "exposed_stall_ms_tok": exposed_stall_tok,
        "pred_ms_tok": pred_ms_tok,
        "offloaded_layers": list(offloaded_layers),
        "top_global_experts": overall_offloaded_counts.most_common(10),
        "layer_stats": layer_stats,
    }


def print_compact_turn_stats(stats: dict[str, Any], k_slots: int) -> None:
    dma_overlap_pct = (
        100.0 * max(0.0, stats["total_dma_ms"] - stats["exposed_wait_ms"]) / stats["total_dma_ms"]
        if stats["total_dma_ms"] > 0
        else 100.0
    )
    layers = stats.get("offloaded_layers") or sorted(stats["layer_stats"].keys())
    layer_span = f"L{layers[0]}-{layers[-1]}"
    top_exp_str = ", ".join(f"E{eid}({cnt})" for eid, cnt in stats["top_global_experts"][:6])
    print("\n" + "-" * 78)
    print(
        f"[Speed] {stats['gen_tokens']} tokens in {stats['elapsed_sec']:.2f}s ({stats['tok_s']:.2f} tok/s) | "
        f"Predictor: {stats['pred_ms_tok']:.3f} ms/tok"
    )
    print(
        f"[VRAM ] Alloc: {stats['alloc_gib']:.2f} GiB | Peak Res: {stats['peak_res_gib']:.2f} / "
        f"{stats['total_vram_gib']:.2f} GiB (Headroom: {stats['vram_headroom_gib']:.2f} GiB, K={k_slots})"
    )
    print(
        f"[Host ] Pinned Expert Pool: {stats['pinned_pool_gib']:.2f} GiB DDR5 | "
        f"Proc RSS/Commit: {stats['proc_rss_gib']:.2f}/{stats['proc_commit_gib']:.2f} GiB"
    )
    print(
        f"[Cache] Decode Hit: {stats['decode_hit_rate_pct']:.2f}% ({stats['decode_hits']}/{stats['decode_lookups']}) | "
        f"L13-15 Hit: {stats['deep_hit_rate_pct']:.2f}% | "
        f"MidGuard: {stats.get('mid_triggers', 0)}/{stats.get('mid_checks', 0)} | "
        f"DriftGuard: {stats['drift_triggers']}/{stats['drift_checks']}"
    )
    print(
        f"[PCIe ] Async DMA: {stats['total_dma_ms']:.1f} ms ({dma_overlap_pct:.1f}% hidden, "
        f"wait={stats['exposed_wait_ms']:.2f} ms) | Miss Sync={stats['demand_miss_copies']} | "
        f"Stall: {stats['exposed_stall_ms_tok']:.2f} ms/tok"
    )
    print(f"[Exprt] Top Active Offloaded Experts ({layer_span}): {top_exp_str if top_exp_str else 'prefill-only (<2 decode toks)'}")
    print("-" * 78 + f" (type /experts for {layer_span} breakdown)")


def print_expert_breakdown(stats: dict[str, Any]) -> None:
    layers = sorted(stats["layer_stats"].keys())
    print("\n" + "=" * 78)
    print(f"PER-LAYER ROUTER ACTIVATION & VRAM CACHE BREAKDOWN (L{layers[0]} -> L{layers[-1]})")
    print("=" * 78)
    print(f"{'Layer':>5} | {'Decode Hit':>11} | {'Hits/Lookups':>13} | {'Unique':>6} | Top Activated Experts (count)")
    print("-" * 78)
    for l, info in stats["layer_stats"].items():
        top_str = ", ".join(f"E{eid}({cnt})" for eid, cnt in info["top_experts"])
        print(
            f"  L{l:02d} | {info['hit_rate_pct']:9.2f}%  | "
            f"{info['hits']:5d}/{info['lookups']:<7d} | {info['unique_experts']:6d} | {top_str}"
        )
    print("=" * 78)


# ==============================================================================
# Interactive Streaming Chat Mode
# ==============================================================================

def run_interactive_chat(args: argparse.Namespace) -> None:
    eng = load_engine_module()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")
    model_key = resolve_model_choice(args.model, eng)
    if not os.path.exists(eng.DRIFT_CKPT_PATH) or not os.path.exists(eng.SCOUT_CKPT_PATH):
        raise FileNotFoundError(
            f"Missing checkpoints in {eng.CHECKPOINTS_DIR}. Run stages 01-03 (--model {model_key}) first."
        )

    device = torch.device("cuda")
    tokenizer = eng.load_pretrained_fast(AutoTokenizer, eng.MODEL_ID)
    drift_ckpt = torch.load(eng.DRIFT_CKPT_PATH, map_location="cpu", weights_only=True)

    model, coordinator, pinned_pool, vram_cache, _ = eng.build_pregate_engine(
        drift_ckpt=drift_ckpt,
        device=device,
        cache_slots=args.k,
        enable_scout=True,
        enable_drift_guard=True,
        stateless_naive=False,
        transport=args.transport,
        use_pack_cache=not args.no_pack,
    )

    tracker = ExpertActivityTracker()
    tracker.attach(model)

    # Warmup 3 tokens so CUDA kernels are compiled before the user's first prompt
    with torch.inference_mode():
        warm = tokenizer("Hello:", return_tensors="pt")
        _ = model.generate(
            input_ids=warm["input_ids"].to(device),
            attention_mask=warm["attention_mask"].to(device),
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    raw_mode = args.raw
    history: list[tuple[str, str]] = []
    last_stats: dict[str, Any] | None = None

    print("\n" + "=" * 78)
    print(f"PREGATE INTERACTIVE CHAT | Model: {eng.MODEL_ID} | Cache: K={args.k} slots/layer")
    print(f"Mode : {'Raw Completion' if raw_mode else 'Dialogue'} | Max New Tokens: {args.max_new_tokens} | Temp: {args.temp}")
    print("Commands: /stats | /experts | /raw | /reset | /compare | /quit")
    print("=" * 78)

    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting PreGate Chat.")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit", "exit", "quit"):
            print("Exiting PreGate Chat.")
            break
        if user_input.lower() == "/reset":
            history.clear()
            print("[Chat history cleared]")
            continue
        if user_input.lower() == "/raw":
            raw_mode = not raw_mode
            print(f"[Switched to {'Raw Completion' if raw_mode else 'Dialogue'} mode]")
            continue
        if user_input.lower() == "/stats":
            if last_stats is None:
                print("[No turns executed yet]")
            else:
                print_compact_turn_stats(last_stats, args.k)
            continue
        if user_input.lower() == "/experts":
            if last_stats is None:
                print("[No turns executed yet]")
            else:
                print_expert_breakdown(last_stats)
            continue
        if user_input.lower().startswith("/compare"):
            print(
                "[Note] Regular OLMoE needs ~14.41 GiB VRAM and cannot load alongside active PreGate on a 16 GB GPU.\n"
                f"To run a side-by-side comparison on your prompt safely, exit chat and run:\n"
                f"  .\\venv\\Scripts\\python.exe scripts\\05_chat.py --compare --k {args.k} --transport {args.transport} --prompt \"Your prompt here\""
            )
            continue

        prompt_text = format_chat_prompt(
            history,
            user_input,
            raw_mode=raw_mode,
            tokenizer=tokenizer,
            model_key=model_key,
        )
        enc = tokenizer(
            prompt_text,
            add_special_tokens=(model_key != "instruct" or raw_mode),
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        prompt_len = input_ids.shape[1]

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        coordinator.telemetry = eng.RuntimeTelemetry()
        tracker.reset()

        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        detailed = True if model_key == "instruct" else wants_detailed_reply(user_input)
        effective_max = args.max_new_tokens if detailed else min(args.max_new_tokens, 96)
        max_ctx = getattr(model.config, "max_position_embeddings", 4096)
        safe_max_new = max(64, min(effective_max, max_ctx - prompt_len - 16))
        stop_markers = ["<|user|>", "<|system|>"] if model_key == "instruct" else STOP_MARKERS
        stop_crit = (
            StoppingCriteriaList(
                [
                    TailStopCriteria(
                        tokenizer,
                        prompt_len,
                        stop_markers,
                        stop_on_blank_line=(not detailed and model_key != "instruct"),
                    )
                ]
            )
            if not raw_mode
            else StoppingCriteriaList()
        )

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": safe_max_new,
            "pad_token_id": tokenizer.eos_token_id,
            "repetition_penalty": 1.10 if model_key == "instruct" else 1.08,
            "no_repeat_ngram_size": 8 if model_key == "instruct" else 6,
            "streamer": streamer,
            "stopping_criteria": stop_crit,
        }
        if args.temp > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = args.temp
            gen_kwargs["top_p"] = 0.9
            gen_kwargs["top_k"] = 50
        else:
            gen_kwargs["do_sample"] = False

        output_holder: dict[str, Any] = {}

        def _run_gen() -> None:
            with torch.inference_mode():
                output_holder["out"] = model.generate(**gen_kwargs)

        t0 = time.perf_counter()
        thread = threading.Thread(target=_run_gen)
        thread.start()

        print("Assistant> ", end="", flush=True)
        collected_chunks: list[str] = []
        for chunk in streamer:
            # Trim partial trailing stop marker visually where simple
            print(chunk, end="", flush=True)
            collected_chunks.append(chunk)
        thread.join()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        out_ids = output_holder["out"]
        gen_toks = int(out_ids.shape[1] - prompt_len)
        full_reply = tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True)
        if not raw_mode and model_key != "instruct":
            for marker in STOP_MARKERS:
                if marker in full_reply:
                    full_reply = full_reply.split(marker, 1)[0]
            if not detailed and "\n\n" in full_reply:
                first_para = full_reply.split("\n\n", 1)[0].strip()
                if len(first_para) >= 12:
                    full_reply = first_para
        full_reply = full_reply.strip()
        print()

        if not raw_mode:
            history.append((user_input, full_reply))

        last_stats = summarize_turn_telemetry(
            coordinator=coordinator,
            vram_cache=vram_cache,
            pinned_pool=pinned_pool,
            tracker=tracker,
            gen_tokens=gen_toks,
            elapsed_sec=elapsed,
            offloaded_layers=eng.OFFLOADED_LAYERS,
        )
        print_compact_turn_stats(last_stats, args.k)


# ==============================================================================
# Isolated Comparison Worker & Orchestrator (--compare)
# ==============================================================================

def _run_compare_worker(
    mode: str,
    prompt: str,
    k_slots: int,
    max_new_tokens: int,
    model_key: str = "base",
    transport: str = "bf16",
    use_pack_cache: bool = True,
) -> dict[str, Any]:
    eng = load_engine_module()
    resolve_model_choice(model_key, eng)
    device = torch.device("cuda")
    tokenizer = eng.load_pretrained_fast(AutoTokenizer, eng.MODEL_ID)

    if mode == "regular":
        t_load0 = time.perf_counter()
        model = eng.load_pretrained_fast(
            AutoModelForCausalLM, eng.MODEL_ID, dtype=torch.bfloat16, device_map="auto"
        )
        model.eval()
        tracker = ExpertActivityTracker()
        tracker.attach(model)

        with torch.inference_mode():
            warm = tokenizer("Warmup:", return_tensors="pt")
            _ = model.generate(
                input_ids=warm["input_ids"].to(device),
                attention_mask=warm["attention_mask"].to(device),
                max_new_tokens=3,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tracker.reset()

        enc = tokenizer(prompt, return_tensors="pt")
        prompt_len = enc["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        host_mem = get_host_memory_gib()
        alloc_gib = torch.cuda.max_memory_allocated() / (1024**3)
        res_gib = torch.cuda.max_memory_reserved() / (1024**3)
        gen_ids = out[0, prompt_len:].tolist()
        reply = tokenizer.decode(gen_ids, skip_special_tokens=True)

        top_experts: Counter[int] = Counter()
        for l in eng.OFFLOADED_LAYERS:
            top_experts.update(tracker.per_layer_counts[l])

        return {
            "mode": "Regular OLMoE (Full VRAM)",
            "load_sec": round(time.perf_counter() - t_load0 - dt, 2),
            "peak_alloc_gib": round(alloc_gib, 2),
            "peak_res_gib": round(res_gib, 2),
            "pinned_gib": 0.0,
            "proc_rss_gib": round(host_mem["proc_rss_gib"], 2),
            "decode_hit_pct": 100.0,
            "deep_hit_pct": 100.0,
            "exposed_stall_ms_tok": 0.0,
            "pred_ms_tok": 0.0,
            "gen_tokens": len(gen_ids),
            "elapsed_sec": round(dt, 2),
            "tok_s": round(len(gen_ids) / max(dt, 1e-6), 2),
            "top_experts": top_experts.most_common(6),
            "token_ids": gen_ids,
            "reply": reply,
        }

    # PreGate mode
    t_load0 = time.perf_counter()
    drift_ckpt = torch.load(eng.DRIFT_CKPT_PATH, map_location="cpu", weights_only=True)
    model, coordinator, pinned_pool, vram_cache, _ = eng.build_pregate_engine(
        drift_ckpt=drift_ckpt,
        device=device,
        cache_slots=k_slots,
        enable_scout=True,
        enable_drift_guard=True,
        stateless_naive=False,
        transport=transport,
        use_pack_cache=use_pack_cache,
    )
    tracker = ExpertActivityTracker()
    tracker.attach(model)

    with torch.inference_mode():
        warm = tokenizer("Warmup:", return_tensors="pt")
        _ = model.generate(
            input_ids=warm["input_ids"].to(device),
            attention_mask=warm["attention_mask"].to(device),
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    coordinator.telemetry = eng.RuntimeTelemetry()
    tracker.reset()

    enc = tokenizer(prompt, return_tensors="pt")
    prompt_len = enc["input_ids"].shape[1]
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    gen_ids = out[0, prompt_len:].tolist()
    stats = summarize_turn_telemetry(
        coordinator=coordinator,
        vram_cache=vram_cache,
        pinned_pool=pinned_pool,
        tracker=tracker,
        gen_tokens=len(gen_ids),
        elapsed_sec=dt,
        offloaded_layers=eng.OFFLOADED_LAYERS,
    )
    return {
        "mode": f"PreGate Triple-AI (K={k_slots})",
        "load_sec": round(time.perf_counter() - t_load0 - dt, 2),
        "peak_alloc_gib": round(stats["peak_alloc_gib"], 2),
        "peak_res_gib": round(stats["peak_res_gib"], 2),
        "pinned_gib": round(stats["pinned_pool_gib"], 2),
        "proc_rss_gib": round(stats["proc_rss_gib"], 2),
        "decode_hit_pct": round(stats["decode_hit_rate_pct"], 2),
        "deep_hit_pct": round(stats["deep_hit_rate_pct"], 2),
        "exposed_stall_ms_tok": round(stats["exposed_stall_ms_tok"], 2),
        "pred_ms_tok": round(stats["pred_ms_tok"], 3),
        "gen_tokens": len(gen_ids),
        "elapsed_sec": round(dt, 2),
        "tok_s": round(stats["tok_s"], 2),
        "top_experts": stats["top_global_experts"][:6],
        "token_ids": gen_ids,
        "reply": tokenizer.decode(gen_ids, skip_special_tokens=True),
    }


def _spawn_compare_worker(
    mode: str,
    prompt: str,
    k_slots: int,
    max_new_tokens: int,
    model_key: str = "base",
    transport: str = "bf16",
    use_pack_cache: bool = True,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--model",
        model_key,
        "--worker",
        mode,
        "--prompt",
        prompt,
        "--k",
        str(k_slots),
        "--max-new-tokens",
        str(max_new_tokens),
        "--transport",
        transport,
    ]
    if not use_pack_cache:
        cmd.append("--no-pack")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("COMPARE_JSON:"):
            return json.loads(line[len("COMPARE_JSON:") :])
    raise RuntimeError(f"Worker '{mode}' did not emit COMPARE_JSON:\n{proc.stdout}\n{proc.stderr}")


def run_comparison(
    prompt: str,
    k_slots: int,
    max_new_tokens: int,
    model_key: str = "base",
    transport: str = "bf16",
    use_pack_cache: bool = True,
) -> None:
    print("=" * 78)
    print(f"SIDE-BY-SIDE COMPARISON: REGULAR OLMoE ({model_key}) vs. PREGATE (K={k_slots}, {transport})")
    print("=" * 78)
    print(f"Prompt ({max_new_tokens} max new tokens):\n  {prompt}\n")

    print("[1/2] Running Regular OLMoE-1B-7B (Full VRAM baseline)...")
    reg = _spawn_compare_worker("regular", prompt, k_slots, max_new_tokens, model_key=model_key, transport=transport, use_pack_cache=use_pack_cache)

    print(f"[2/2] Running PreGate 3-Stage Cascade (K={k_slots}, {transport} pinned DDR5)...")
    pg = _spawn_compare_worker("pregate", prompt, k_slots, max_new_tokens, model_key=model_key, transport=transport, use_pack_cache=use_pack_cache)

    reg_toks = reg["token_ids"]
    pg_toks = pg["token_ids"]
    n_cmp = min(len(reg_toks), len(pg_toks))
    matches = sum(1 for i in range(n_cmp) if reg_toks[i] == pg_toks[i])
    vram_saved_gib = reg["peak_res_gib"] - pg["peak_res_gib"]
    vram_saved_pct = 100.0 * vram_saved_gib / max(reg["peak_res_gib"], 1e-6)

    print("\n" + "=" * 78)
    print("OUTPUT COMPARISON (GREEDY DECODING)")
    print("=" * 78)
    print(f"Exact Token Parity : {matches}/{n_cmp} tokens identical ({100.0 * matches / max(1, n_cmp):.2f}%)")
    print("\n--- Regular OLMoE Output ---")
    print(reg["reply"].strip())
    print(f"\n--- PreGate (K={k_slots}, {transport}) Output ---")
    print(pg["reply"].strip())

    print("\n" + "=" * 78)
    print("SYSTEM RESOURCE & PERFORMANCE COMPARISON")
    print("=" * 78)
    print(
        "| Metric | Regular OLMoE (Full VRAM) | "
        f"PreGate 3-Stage Cascade (K={k_slots}) |"
    )
    print("| :--- | ---: | ---: |")
    print(f"| Peak VRAM Allocated (GiB) | {reg['peak_alloc_gib']:.2f} | {pg['peak_alloc_gib']:.2f} |")
    print(f"| Peak VRAM Reserved (GiB) | {reg['peak_res_gib']:.2f} | {pg['peak_res_gib']:.2f} ({-vram_saved_pct:.1f}%) |")
    print(f"| Pinned DDR5 Expert Pool (GiB) | {reg['pinned_gib']:.2f} | {pg['pinned_gib']:.2f} |")
    print(f"| Process Host RSS (GiB) | {reg['proc_rss_gib']:.2f} | {pg['proc_rss_gib']:.2f} |")
    print(f"| Decode Cache Hit Rate | {reg['decode_hit_pct']:.2f}% | {pg['decode_hit_pct']:.2f}% |")
    print(f"| Deep Layer L13-15 Hit Rate | {reg['deep_hit_pct']:.2f}% | {pg['deep_hit_pct']:.2f}% |")
    print(f"| Cascade Predictors (ms/tok) | {reg['pred_ms_tok']:.3f} | {pg['pred_ms_tok']:.3f} |")
    print(f"| Exposed PCIe Stall (ms/tok) | {reg['exposed_stall_ms_tok']:.2f} | {pg['exposed_stall_ms_tok']:.2f} |")
    print(f"| Throughput (tok/s) | {reg['tok_s']:.2f} | {pg['tok_s']:.2f} |")
    reg_exp = ", ".join(f"E{e}({c})" for e, c in reg["top_experts"][:5])
    pg_exp = ", ".join(f"E{e}({c})" for e, c in pg["top_experts"][:5])
    print(f"| Top Offloaded Experts | {reg_exp} | {pg_exp} |")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="PreGate Interactive Chat & Regular-vs-PreGate Comparator")
    parser.add_argument("--model", type=str, default="auto", choices=["auto", "base", "instruct"], help="Model variant")
    parser.add_argument("--k", type=int, default=16, help="Hot VRAM cache slots per layer (e.g., 8, 12, 16, 24)")
    parser.add_argument("--transport", type=str, default="bf16", choices=["bf16", "int8"], help="Offloaded expert transport format")
    parser.add_argument("--no-pack", action="store_true", help="Disable pre-packed cold-start cache files")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Max tokens per reply")
    parser.add_argument("--temp", type=float, default=0.2, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--raw", action="store_true", help="Use raw prompt completion instead of User/Assistant wrapper")
    parser.add_argument("--compare", action="store_true", help="Run Regular OLMoE vs. PreGate comparison on a prompt")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Explain in simple terms why Mixture-of-Experts language models use less compute per token than dense models:",
        help="Prompt for --compare mode",
    )
    parser.add_argument("--worker", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    eng_tmp = load_engine_module()
    resolved_model = resolve_model_choice(args.model, eng_tmp)

    if args.worker is not None:
        res = _run_compare_worker(
            args.worker,
            args.prompt,
            args.k,
            args.max_new_tokens,
            model_key=resolved_model,
            transport=args.transport,
            use_pack_cache=not args.no_pack,
        )
        print("COMPARE_JSON:" + json.dumps(res))
        return

    if args.compare:
        run_comparison(
            args.prompt,
            k_slots=args.k,
            max_new_tokens=args.max_new_tokens,
            model_key=resolved_model,
            transport=args.transport,
            use_pack_cache=not args.no_pack,
        )
        return

    run_interactive_chat(args)


if __name__ == "__main__":
    main()

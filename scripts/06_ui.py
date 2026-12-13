"""
Stage 6: Local Web UI for PreGate Streaming Chat, Live Telemetry & Baseline Comparison.

Usage:
    python scripts/06_ui.py [--host 127.0.0.1] [--port 7860] [--k 16]

Features:
  - ChatGPT-style streaming UI powered by ThreadingHTTPServer + Server-Sent Events (SSE)
  - Live telemetry sidebar: VRAM allocated/reserved vs. 14.41 GiB OLMoE baseline,
    Pinned DDR5 pool & host RSS/commit, Decode Cache Hit %, Deep L13-15 Hit %,
    Async DMA Overlap %, MidGuard/DriftGuard triggers, and Layer L02-L15 expert maps
  - Regular vs. PreGate Comparison tab: embeds Stage 4 evaluation plots + tables and
    supports live isolated side-by-side generation (safely unloads interactive engine
    before running the 14.41 GiB regular baseline so 16 GB VRAM never overflows).
"""

from __future__ import annotations

import argparse
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse

import torch
from transformers import AutoTokenizer, StoppingCriteriaList, TextIteratorStreamer


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(REPO_ROOT, "assets")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
RESULTS_JSON_PATH = os.path.join(RESULTS_DIR, "benchmark_results.json")
RESULTS_INSTRUCT_JSON_PATH = os.path.join(RESULTS_DIR, "benchmark_results_instruct.json")


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


eng = _load_module("pregate_engine", os.path.join(SCRIPTS_DIR, "03_async_engine.py"))
chat_mod = _load_module("pregate_chat", os.path.join(SCRIPTS_DIR, "05_chat.py"))


class EngineState:
    """Thread-safe holder managing the active PreGate runtime and safe unload/reload."""

    def __init__(
        self,
        initial_k: int,
        initial_model: str = "auto",
        initial_transport: str = "bf16",
        use_pack_cache: bool = True,
    ) -> None:
        self.lock = threading.Lock()
        self.status: str = "loading"  # loading | ready | comparing | reloading | unloaded | error
        self.error: str | None = None
        self.k_slots: int = initial_k
        self.model_key: str = chat_mod.resolve_model_choice(initial_model, eng)
        self.transport: str = initial_transport
        self.use_pack_cache: bool = use_pack_cache

        self.tokenizer: AutoTokenizer | None = None
        self.model: Any = None
        self.coordinator: Any = None
        self.pinned_pool: Any = None
        self.vram_cache: Any = None
        self.hook_handles: list[Any] = []
        self.tracker: Any = None
        self.device: torch.device = torch.device("cuda")
        self.history: list[tuple[str, str]] = []
        self.last_stats: dict[str, Any] | None = None

    def load(
        self,
        k_slots: int | None = None,
        model_key: str | None = None,
        transport: str | None = None,
    ) -> None:
        with self.lock:
            self._load_unlocked(
                k_slots if k_slots is not None else self.k_slots,
                model_key if model_key is not None else self.model_key,
                transport if transport is not None else self.transport,
            )

    def unload(self) -> None:
        with self.lock:
            self._unload_unlocked()
            self.status = "unloaded"
            self.error = None

    def _unload_unlocked(self) -> None:
        if self.tracker is not None:
            self.tracker.remove()
            self.tracker = None
        for h in self.hook_handles:
            h.remove()
        self.hook_handles.clear()
        self.model = None
        self.coordinator = None
        self.vram_cache = None
        self.pinned_pool = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def _load_unlocked(
        self,
        k_slots: int,
        model_key: str | None = None,
        transport: str | None = None,
    ) -> None:
        try:
            self.status = "loading"
            self.error = None
            prev_model = self.model_key
            if model_key is not None:
                self.model_key = chat_mod.resolve_model_choice(model_key, eng)
            else:
                eng.configure_model_variant(self.model_key)
            if transport is not None:
                self.transport = transport
            if self.model_key != prev_model:
                self.tokenizer = None
            self.k_slots = k_slots
            self._unload_unlocked()

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU is required.")
            if not os.path.exists(eng.DRIFT_CKPT_PATH) or not os.path.exists(eng.SCOUT_CKPT_PATH):
                raise FileNotFoundError(
                    f"Missing checkpoints in {eng.CHECKPOINTS_DIR}. Run stages 01-03 (--model {self.model_key}) first."
                )

            if self.tokenizer is None:
                self.tokenizer = eng.load_pretrained_fast(AutoTokenizer, eng.MODEL_ID)

            drift_ckpt = torch.load(eng.DRIFT_CKPT_PATH, map_location="cpu", weights_only=True)
            model, coordinator, pinned_pool, vram_cache, hook_handles = eng.build_pregate_engine(
                drift_ckpt=drift_ckpt,
                device=self.device,
                cache_slots=k_slots,
                enable_scout=True,
                enable_drift_guard=True,
                stateless_naive=False,
                transport=self.transport,
                use_pack_cache=self.use_pack_cache,
            )
            tracker = chat_mod.ExpertActivityTracker()
            tracker.attach(model)

            # Warm CUDA kernels cleanly
            with torch.inference_mode():
                warm = self.tokenizer("Hello:", return_tensors="pt")
                _ = model.generate(
                    input_ids=warm["input_ids"].to(self.device),
                    attention_mask=warm["attention_mask"].to(self.device),
                    max_new_tokens=3,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            self.model = model
            self.coordinator = coordinator
            self.pinned_pool = pinned_pool
            self.vram_cache = vram_cache
            self.hook_handles = hook_handles
            self.tracker = tracker
            self.status = "ready"
        except Exception as exc:
            self.status = "error"
            self.error = str(exc)
            raise

    def snapshot(self) -> dict[str, Any]:
        host = chat_mod.get_host_memory_gib()
        total_vram = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        alloc_gib = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        res_gib = torch.cuda.max_memory_reserved() / (1024**3) if torch.cuda.is_available() else 0.0
        pinned_gib = (
            self.pinned_pool.total_bytes / (1024**3) if self.pinned_pool is not None else 0.0
        )
        bench_path = (
            RESULTS_INSTRUCT_JSON_PATH
            if self.model_key == "instruct" and os.path.exists(RESULTS_INSTRUCT_JSON_PATH)
            else RESULTS_JSON_PATH
        )
        bench = None
        if os.path.exists(bench_path):
            with open(bench_path, "r", encoding="utf-8") as f:
                bench = json.load(f)

        instruct_ready = os.path.exists(
            os.path.join(eng.REPO_ROOT, "checkpoints", "instruct", "drift_guard.pt")
        )
        return {
            "status": self.status,
            "error": self.error,
            "k_slots": self.k_slots,
            "transport": self.transport,
            "model_key": self.model_key,
            "instruct_ready": instruct_ready,
            "model_id": eng.MODEL_ID,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "total_vram_gib": round(total_vram, 2),
            "alloc_vram_gib": round(alloc_gib, 2),
            "peak_res_vram_gib": round(res_gib, 2),
            "pinned_gib": round(pinned_gib, 2),
            "proc_rss_gib": round(host["proc_rss_gib"], 2),
            "proc_commit_gib": round(host["proc_commit_gib"], 2),
            "sys_ram_used_gib": round(host["sys_ram_used_gib"], 2),
            "sys_ram_total_gib": round(host["sys_ram_total_gib"], 2),
            "history_turns": len(self.history),
            "last_stats": self.last_stats,
            "benchmark_results": bench,
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PreGate Runtime Studio</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #121722;
    --panel-2: #171e2c;
    --border: #252f42;
    --text: #e5ecf4;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand h1 { font-size: 16px; margin: 0; font-weight: 700; letter-spacing: 0.2px; }
  .pill {
    font-family: var(--mono);
    font-size: 11px;
    padding: 3px 8px;
    border-radius: 999px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .pill.ready { color: var(--green); border-color: rgba(16,185,129,0.4); }
  .pill.busy { color: var(--amber); border-color: rgba(245,158,11,0.4); }
  .pill.error { color: var(--red); border-color: rgba(239,68,68,0.4); }
  .tabs { display: flex; gap: 6px; }
  .tab-btn {
    background: transparent;
    color: var(--muted);
    border: 1px solid transparent;
    padding: 6px 12px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
  }
  .tab-btn.active {
    background: var(--panel-2);
    color: var(--text);
    border-color: var(--border);
  }
  main {
    flex: 1;
    display: flex;
    min-height: 0;
    overflow: hidden;
  }
  .view { display: none; width: 100%; height: 100%; }
  .view.active { display: flex; }

  /* Chat Layout */
  .chat-col {
    flex: 1;
    display: flex;
    flex-direction: column;
    min-width: 0;
    border-right: 1px solid var(--border);
  }
  .controls-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    padding: 8px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    font-size: 12px;
    color: var(--muted);
  }
  .controls-bar label { display: flex; align-items: center; gap: 5px; }
  select, input[type="number"], input[type="text"], textarea {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 12px;
    font-family: inherit;
  }
  button.btn {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  button.btn:hover:not(:disabled) { border-color: var(--accent); }
  button.btn.primary { background: #0284c7; border-color: #0ea5e9; color: #fff; }
  button.btn:disabled { opacity: 0.45; cursor: not-allowed; }

  .messages {
    flex: 1;
    overflow-y: auto;
    padding: 18px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .msg {
    max-width: 820px;
    padding: 12px 15px;
    border-radius: 10px;
    line-height: 1.5;
    font-size: 14px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .msg.user {
    align-self: flex-end;
    background: #172554;
    border: 1px solid #1e3a8a;
  }
  .msg.assistant {
    align-self: flex-start;
    background: var(--panel);
    border: 1px solid var(--border);
    width: 100%;
  }
  .msg-role {
    font-family: var(--mono);
    font-size: 10px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 4px;
  }
  .composer {
    padding: 12px 16px;
    background: var(--panel);
    border-top: 1px solid var(--border);
    display: flex;
    gap: 10px;
  }
  .composer textarea {
    flex: 1;
    resize: none;
    height: 52px;
    font-size: 13px;
    padding: 10px;
  }

  /* Telemetry Sidebar */
  .telemetry-col {
    width: 450px;
    background: var(--panel);
    overflow-y: auto;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 11px 13px;
  }
  .card-title {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: var(--muted);
    margin: 0 0 8px 0;
    font-weight: 700;
  }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .stat-box { background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; }
  .stat-label { font-size: 11px; color: var(--muted); }
  .stat-val { font-family: var(--mono); font-size: 16px; font-weight: 700; margin-top: 2px; }
  .stat-sub { font-family: var(--mono); font-size: 10px; color: var(--muted); margin-top: 2px; }

  .bar-track {
    position: relative;
    height: 12px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: hidden;
    margin: 6px 0;
  }
  .bar-fill { height: 100%; background: var(--green); transition: width 0.25s ease; }
  .bar-marker {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: var(--red);
  }
  .layer-row {
    display: grid;
    grid-template-columns: 38px 60px 1fr;
    align-items: center;
    gap: 8px;
    font-family: var(--mono);
    font-size: 11px;
    margin-bottom: 5px;
  }
  .layer-bar { height: 7px; background: var(--bg); border-radius: 4px; overflow: hidden; }
  .layer-bar > div { height: 100%; background: var(--accent); }
  .expert-chips { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 4px; }
  .chip {
    font-family: var(--mono);
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 4px;
    background: var(--bg);
    border: 1px solid var(--border);
    color: var(--accent);
  }

  /* Compare Tab */
  .compare-wrap {
    width: 100%;
    overflow-y: auto;
    padding: 18px 24px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .compare-inputs { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  .compare-inputs input[type="text"] { flex: 1; min-width: 260px; padding: 8px 10px; }
  .compare-outputs { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .output-box {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px;
    font-size: 13px;
    white-space: pre-wrap;
    min-height: 110px;
    line-height: 1.45;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12px; font-family: var(--mono); }
  th, td { padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  .plots-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .plots-grid img { width: 100%; border-radius: 8px; border: 1px solid var(--border); background: #fff; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>PreGate Runtime Studio</h1>
    <span id="status-pill" class="pill busy">Initializing...</span>
    <span id="gpu-pill" class="pill">GPU: detecting...</span>
  </div>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('chat')">Interactive Chat &amp; Telemetry</button>
    <button class="tab-btn" onclick="switchTab('compare')">Regular vs. PreGate Comparison</button>
    <button id="power-btn" class="btn" onclick="toggleModelPower()" title="Unload model from VRAM &amp; RAM or reload">Unload Model</button>
    <button id="shutdown-btn" class="btn" style="border-color:rgba(239,68,68,0.45);color:#fca5a5" onclick="shutdownServer()" title="Unload model and stop the background server">Shutdown UI</button>
  </div>
</header>

<main>
  <!-- TAB 1: CHAT + LIVE TELEMETRY -->
  <section id="tab-chat" class="view active">
    <div class="chat-col">
      <div class="controls-bar">
        <label>Model:
          <select id="model-select" onchange="reloadK()">
            <option value="base">OLMoE-1B-7B (Base)</option>
            <option value="instruct">OLMoE-1B-7B-Instruct (Chat)</option>
          </select>
        </label>
        <label>VRAM Slots (K):
          <select id="k-select" onchange="reloadK()">
            <option value="8">K = 8 (~4.01 GiB)</option>
            <option value="12">K = 12 (~4.67 GiB)</option>
            <option value="16" selected>K = 16 (~5.32 GiB)</option>
            <option value="24">K = 24 (~6.63 GiB)</option>
          </select>
        </label>
        <label>Transport:
          <select id="transport-select" onchange="reloadK()">
            <option value="bf16" selected>BF16 (Exact 100%)</option>
            <option value="int8">INT8 (5.3G DDR5)</option>
          </select>
        </label>
        <label>Max Tokens:
          <input id="max-tokens" type="number" value="2048" min="8" max="4096" style="width:78px">
        </label>
        <label>Temp:
          <input id="temp" type="number" value="0.2" min="0.0" max="1.5" step="0.1" style="width:62px">
        </label>
        <label><input id="raw-mode" type="checkbox"> Raw Completion Mode</label>
        <button class="btn" onclick="resetChat()">Clear Chat</button>
      </div>

      <div id="messages" class="messages">
        <div class="msg assistant">
          <div class="msg-role">System</div>
          <div>Ready once model finishes streaming into VRAM &amp; pinned DDR5. Ask a question below to stream tokens and inspect live VRAM, cache hit rates, PCIe DMA overlap, and active MoE experts per layer.</div>
        </div>
      </div>

      <div class="composer">
        <textarea id="prompt-input" placeholder="Ask OLMoE-1B-7B something... (Enter to send, Shift+Enter for newline)"></textarea>
        <button id="send-btn" class="btn primary" onclick="sendChat()">Send</button>
      </div>
    </div>

    <aside class="telemetry-col">
      <div class="card">
        <h3 class="card-title">Memory Budget (GPU VRAM + Pinned DDR5)</h3>
        <div class="stat-label" id="vram-label">VRAM: -- / -- GiB (Unmodified baseline: 14.41 GiB)</div>
        <div class="bar-track" title="Red line marks Unmodified OLMoE 14.41 GiB baseline">
          <div id="vram-fill" class="bar-fill" style="width: 0%"></div>
          <div id="baseline-marker" class="bar-marker" style="left: 90.7%"></div>
        </div>
        <div class="grid-2" style="margin-top:8px">
          <div class="stat-box">
            <div class="stat-label">Peak VRAM Reserved</div>
            <div id="m-vram" class="stat-val">--</div>
            <div id="m-vram-sub" class="stat-sub">--</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Pinned DDR5 + RSS</div>
            <div id="m-host" class="stat-val">--</div>
            <div id="m-host-sub" class="stat-sub">--</div>
          </div>
        </div>
      </div>

      <div class="card">
        <h3 class="card-title">Last Turn Execution &amp; PCIe Overlap</h3>
        <div class="grid-2">
          <div class="stat-box">
            <div class="stat-label">Decode Throughput</div>
            <div id="m-speed" class="stat-val">--</div>
            <div id="m-speed-sub" class="stat-sub">--</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Decode Cache Hit</div>
            <div id="m-hit" class="stat-val">--</div>
            <div id="m-hit-sub" class="stat-sub">--</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Async DMA Overlap</div>
            <div id="m-dma" class="stat-val">--</div>
            <div id="m-dma-sub" class="stat-sub">--</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Cascade Guards (L6 / L11)</div>
            <div id="m-drift" class="stat-val">--</div>
            <div id="m-drift-sub" class="stat-sub">--</div>
          </div>
        </div>
      </div>

      <div class="card">
        <h3 class="card-title">Top Active Experts (Layers 2-15)</h3>
        <div id="expert-chips" class="expert-chips">
          <span class="stat-sub">Send a message to capture router expert activations.</span>
        </div>
      </div>

      <div class="card">
        <h3 class="card-title">Per-Layer Cache Hit &amp; Hot Experts (L02 - L15)</h3>
        <div id="layer-breakdown" class="stat-sub">Waiting for first turn...</div>
      </div>
    </aside>
  </section>

  <!-- TAB 2: COMPARISON -->
  <section id="tab-compare" class="view">
    <div class="compare-wrap">
      <div class="card">
        <h3 class="card-title">Live Side-by-Side Comparison (Safe Sequential Isolation for 16 GB VRAM)</h3>
        <div class="compare-inputs">
          <input id="cmp-prompt" type="text" value="Explain in simple terms why Mixture-of-Experts language models use less compute per token than dense models:">
          <label>Max Tokens: <input id="cmp-max" type="number" value="64" min="16" max="256" style="width:72px"></label>
          <button id="cmp-btn" class="btn primary" onclick="runLiveCompare()">Run Regular vs. PreGate Comparison</button>
        </div>
        <div id="cmp-status" class="stat-sub" style="margin-top:8px">
          Note: Unmodified OLMoE uses ~13.9-14.4 GiB VRAM, so live comparison temporarily pauses the chat engine, runs both cleanly in isolated workers (~30s total), and reloads chat automatically.
        </div>
      </div>

      <div id="cmp-live-results" class="card" style="display:none">
        <h3 id="cmp-parity-title" class="card-title">Live Output &amp; Resource Comparison</h3>
        <div class="compare-outputs" style="margin-bottom:12px">
          <div>
            <div class="msg-role">Regular OLMoE (Full VRAM)</div>
            <div id="cmp-out-reg" class="output-box"></div>
          </div>
          <div>
            <div class="msg-role">PreGate Triple-AI</div>
            <div id="cmp-out-pg" class="output-box"></div>
          </div>
        </div>
        <table id="cmp-live-table"></table>
      </div>

      <div class="card">
        <h3 class="card-title">Verified Stage 4 Benchmark Suite (`results/benchmark_results.json`)</h3>
        <table id="bench-table"></table>
      </div>

      <div class="plots-grid">
        <img id="img-bench-plot" src="/assets/pregate_benchmark_results.png" alt="PreGate Systems Evaluation">
        <img id="img-scout-plot" src="/assets/scout_training_metrics.png" alt="ScoutNet Training Metrics">
      </div>
    </div>
  </section>
</main>

<script>
let isBusy = false;
let chatHistory = [];

function switchTab(name) {
  document.querySelectorAll('.tab-btn').forEach((b, i) => {
    b.classList.toggle('active', (i === 0 && name === 'chat') || (i === 1 && name === 'compare'));
  });
  document.getElementById('tab-chat').classList.toggle('active', name === 'chat');
  document.getElementById('tab-compare').classList.toggle('active', name === 'compare');
}

function updateGlobalStatus(data) {
  const pill = document.getElementById('status-pill');
  pill.textContent = data.status.toUpperCase() + (data.status === 'ready' ? ` (${data.model_key}, ${data.transport || 'bf16'}, K=${data.k_slots})` : '');
  pill.className = 'pill ' + (data.status === 'ready' ? 'ready' : data.status === 'error' ? 'error' : 'busy');
  document.getElementById('gpu-pill').textContent = `${data.gpu_name} | ${data.total_vram_gib} GiB VRAM`;
  document.getElementById('k-select').value = String(data.k_slots);
  if (data.transport) document.getElementById('transport-select').value = String(data.transport);
  const isInst = data.model_key === 'instruct';
  document.getElementById('img-bench-plot').src = isInst ? '/assets/pregate_benchmark_results_instruct.png' : '/assets/pregate_benchmark_results.png';
  document.getElementById('img-scout-plot').src = isInst ? '/assets/scout_training_metrics_instruct.png' : '/assets/scout_training_metrics.png';
  const msel = document.getElementById('model-select');
  msel.value = data.model_key || 'base';
  const instOpt = msel.querySelector('option[value="instruct"]');
  if (instOpt) instOpt.disabled = !data.instruct_ready;

  const pbtn = document.getElementById('power-btn');
  if (data.status === 'unloaded') {
    pbtn.textContent = 'Load Model';
    pbtn.disabled = isBusy;
  } else {
    pbtn.textContent = 'Unload Model';
    pbtn.disabled = (data.status !== 'ready') || isBusy;
  }

  const res = data.peak_res_vram_gib || 0;
  const tot = data.total_vram_gib || 16;
  const pct = Math.min(100, (res / tot) * 100);
  const basePct = Math.min(100, (14.41 / tot) * 100);
  document.getElementById('vram-fill').style.width = pct.toFixed(1) + '%';
  document.getElementById('baseline-marker').style.left = basePct.toFixed(1) + '%';
  document.getElementById('vram-label').textContent =
    `VRAM Peak Reserved: ${res.toFixed(2)} / ${tot.toFixed(2)} GiB (Red line: 14.41 GiB baseline)`;
  document.getElementById('m-vram').textContent = `${res.toFixed(2)} GiB`;
  document.getElementById('m-vram-sub').textContent =
    `Alloc: ${(data.alloc_vram_gib || 0).toFixed(2)} GiB | Free: ${(tot - res).toFixed(2)} GiB`;
  document.getElementById('m-host').textContent = `${(data.pinned_gib || 0).toFixed(2)} GiB`;
  document.getElementById('m-host-sub').textContent =
    `RSS: ${(data.proc_rss_gib || 0).toFixed(2)} GiB | Commit: ${(data.proc_commit_gib || 0).toFixed(2)} GiB`;

  document.getElementById('send-btn').disabled = (data.status !== 'ready') || isBusy;
  document.getElementById('cmp-btn').disabled = (data.status !== 'ready') || isBusy;

  if (data.benchmark_results) renderBenchmarkTable(data.benchmark_results);
  if (data.last_stats && data.status !== 'unloaded') renderTurnStats(data.last_stats);
}

function renderTurnStats(s) {
  document.getElementById('m-vram').textContent = `${s.peak_res_gib.toFixed(2)} GiB`;
  document.getElementById('m-vram-sub').textContent =
    `Alloc: ${s.alloc_gib.toFixed(2)} GiB | Headroom: ${s.vram_headroom_gib.toFixed(2)} GiB`;
  document.getElementById('m-host').textContent = `${s.pinned_pool_gib.toFixed(2)} GiB`;
  document.getElementById('m-host-sub').textContent =
    `RSS: ${s.proc_rss_gib.toFixed(2)} GiB | Commit: ${s.proc_commit_gib.toFixed(2)} GiB`;

  const resPct = Math.min(100, (s.peak_res_gib / s.total_vram_gib) * 100);
  document.getElementById('vram-fill').style.width = resPct.toFixed(1) + '%';
  document.getElementById('vram-label').textContent =
    `VRAM Peak Reserved: ${s.peak_res_gib.toFixed(2)} / ${s.total_vram_gib.toFixed(2)} GiB (Red line: 14.41 GiB baseline)`;

  document.getElementById('m-speed').textContent = `${s.tok_s.toFixed(2)} tok/s`;
  document.getElementById('m-speed-sub').textContent =
    `${s.gen_tokens} toks in ${s.elapsed_sec.toFixed(2)}s | Pred ${s.pred_ms_tok.toFixed(3)} ms/tok`;
  document.getElementById('m-hit').textContent = `${s.decode_hit_rate_pct.toFixed(2)}%`;
  document.getElementById('m-hit-sub').textContent =
    `${s.decode_hits}/${s.decode_lookups} | L13-15: ${s.deep_hit_rate_pct.toFixed(2)}%`;

  const ov = s.total_dma_ms > 0 ? Math.max(0, 100 * (s.total_dma_ms - s.exposed_wait_ms) / s.total_dma_ms) : 100;
  document.getElementById('m-dma').textContent = `${ov.toFixed(1)}%`;
  document.getElementById('m-dma-sub').textContent =
    `DMA ${s.total_dma_ms.toFixed(1)} ms | Wait ${s.exposed_wait_ms.toFixed(2)} ms | Stall ${s.exposed_stall_ms_tok.toFixed(2)} ms/tok`;

  document.getElementById('m-drift').textContent = `L6:${s.mid_triggers || 0} | L11:${s.drift_triggers}`;
  document.getElementById('m-drift-sub').textContent =
    `Async: ${s.prefetched_copies}+${(s.mid_patch_copies || 0) + s.drift_patch_copies} | Sync Miss: ${s.demand_miss_copies}`;

  const chips = document.getElementById('expert-chips');
  if (s.top_global_experts && s.top_global_experts.length) {
    chips.innerHTML = s.top_global_experts
      .map(([eid, cnt]) => `<span class="chip">E${eid} (${cnt})</span>`)
      .join('');
  } else {
    chips.innerHTML = '<span class="stat-sub">No decode steps recorded.</span>';
  }

  const lb = document.getElementById('layer-breakdown');
  const layers = Object.keys(s.layer_stats || {}).sort((a, b) => Number(a) - Number(b));
  lb.innerHTML = layers.map(l => {
    const info = s.layer_stats[l];
    const exps = (info.top_experts || []).slice(0, 3).map(([e, c]) => `E${e}:${c}`).join(' ');
    return `<div class="layer-row">
      <span>L${String(l).padStart(2, '0')}</span>
      <span>${info.hit_rate_pct.toFixed(1)}%</span>
      <div>
        <div class="layer-bar"><div style="width:${info.hit_rate_pct.toFixed(1)}%"></div></div>
        <div style="font-size:10px;color:var(--muted);margin-top:2px">${exps}</div>
      </div>
    </div>`;
  }).join('');
}

function renderBenchmarkTable(bench) {
  const base = bench.baseline_unmodified;
  const rows = [
    {
      label: 'Unmodified OLMoE (Resident VRAM)*',
      vram: base.peak_vram_reserved_gib,
      hit: '100% resident',
      deep: '100% resident',
      stall: '0.00',
      tok: base.throughput_tok_s.toFixed(2),
    },
    ...bench.ablation_k16.map(r => ({
      label: r.label,
      vram: r.peak_vram_reserved_gib,
      hit: r.overall_decode_hit_rate_pct.toFixed(2) + '%',
      deep: r.deep_l13_l15_hit_rate_pct.toFixed(2) + '%',
      stall: r.exposed_pcie_stall_ms_per_tok.toFixed(2),
      tok: r.throughput_tok_s.toFixed(2),
    })),
    ...bench.pareto_sweep.filter(r => r.k_slots !== 16).map(r => ({
      label: `PreGate Full Triple-AI (K=${r.k_slots})`,
      vram: r.peak_vram_reserved_gib,
      hit: r.overall_decode_hit_rate_pct.toFixed(2) + '%',
      deep: r.deep_l13_l15_hit_rate_pct.toFixed(2) + '%',
      stall: r.exposed_pcie_stall_ms_per_tok.toFixed(2),
      tok: r.throughput_tok_s.toFixed(2),
    })),
  ];
  document.getElementById('bench-table').innerHTML =
    `<tr><th>Configuration</th><th>Peak VRAM (GiB)</th><th>Decode Hit</th><th>L13-15 Hit</th><th>PCIe Stall (ms/tok)</th><th>Throughput (tok/s)</th></tr>` +
    rows.map(r => `<tr><td>${r.label}</td><td>${r.vram.toFixed(2)}</td><td>${r.hit}</td><td>${r.deep}</td><td>${r.stall}</td><td>${r.tok}</td></tr>`).join('');
}

function appendMsg(role, text) {
  const container = document.getElementById('messages');
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  const rdiv = document.createElement('div');
  rdiv.className = 'msg-role';
  const mKey = (document.getElementById('model-select') || {}).value || 'instruct';
  rdiv.textContent = role === 'user' ? 'You' : (mKey === 'instruct' ? 'OLMoE-1B-7B-Instruct (PreGate)' : 'OLMoE-1B-7B-Base (PreGate)');
  const body = document.createElement('div');
  body.textContent = text;
  div.appendChild(rdiv);
  div.appendChild(body);
  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
  return body;
}

async function sendChat() {
  const input = document.getElementById('prompt-input');
  const msg = input.value.trim();
  if (!msg || isBusy) return;

  isBusy = true;
  document.getElementById('send-btn').disabled = true;
  input.value = '';
  appendMsg('user', msg);
  const assistantBody = appendMsg('assistant', '');

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        message: msg,
        history: chatHistory,
        raw_mode: document.getElementById('raw-mode').checked,
        max_new_tokens: Number(document.getElementById('max-tokens').value || 128),
        temp: Number(document.getElementById('temp').value || 0),
      }),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const rawEvt = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        const lines = rawEvt.split('\n');
        let evtType = 'message';
        let dataStr = '';
        for (const l of lines) {
          if (l.startsWith('event:')) evtType = l.slice(6).trim();
          if (l.startsWith('data:')) dataStr += l.slice(5).trim();
        }
        if (!dataStr) continue;
        const payload = JSON.parse(dataStr);
        if (evtType === 'token') {
          assistantBody.textContent += payload.text;
          const m = document.getElementById('messages');
          m.scrollTop = m.scrollHeight;
        } else if (evtType === 'done') {
          assistantBody.textContent = payload.reply;
          if (!document.getElementById('raw-mode').checked) {
            chatHistory.push([msg, payload.reply]);
          }
          renderTurnStats(payload.stats);
        } else if (evtType === 'error') {
          assistantBody.textContent = 'Error: ' + payload.error;
        }
      }
    }
  } catch (e) {
    assistantBody.textContent = 'Request failed: ' + e;
  } finally {
    isBusy = false;
    pollStatus();
  }
}

async function resetChat() {
  chatHistory = [];
  await fetch('/api/reset', { method: 'POST' });
  document.getElementById('messages').innerHTML =
    '<div class="msg assistant"><div class="msg-role">System</div><div>Chat history cleared.</div></div>';
}

async function reloadK() {
  if (isBusy) return;
  const k = Number(document.getElementById('k-select').value);
  const modelKey = document.getElementById('model-select').value;
  const transport = document.getElementById('transport-select').value;
  isBusy = true;
  document.getElementById('status-pill').textContent = `RELOADING (${modelKey}, ${transport}, K=${k})...`;
  document.getElementById('status-pill').className = 'pill busy';
  await fetch('/api/reload', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ k, model: modelKey, transport }),
  });
  isBusy = false;
  await pollStatus();
}

async function toggleModelPower() {
  if (isBusy) return;
  const pbtn = document.getElementById('power-btn');
  isBusy = true;
  pbtn.disabled = true;
  if (pbtn.textContent === 'Unload Model') {
    document.getElementById('status-pill').textContent = 'UNLOADING...';
    document.getElementById('status-pill').className = 'pill busy';
    await fetch('/api/unload', { method: 'POST' });
    appendMsg('assistant', 'Model unloaded. GPU VRAM and pinned DDR5 RAM have been released. Click "Load Model" anytime to resume.');
  } else {
    const k = Number(document.getElementById('k-select').value || 16);
    const modelKey = document.getElementById('model-select').value;
    const transport = document.getElementById('transport-select').value;
    document.getElementById('status-pill').textContent = `LOADING (${modelKey}, ${transport}, K=${k})...`;
    document.getElementById('status-pill').className = 'pill busy';
    await fetch('/api/reload', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ k, model: modelKey, transport }),
    });
  }
  isBusy = false;
  await pollStatus();
}

async function shutdownServer() {
  if (isBusy) return;
  isBusy = true;
  document.getElementById('status-pill').textContent = 'SHUTTING DOWN...';
  document.getElementById('status-pill').className = 'pill error';
  try {
    await fetch('/api/shutdown', { method: 'POST' });
  } catch (e) {}
  document.getElementById('status-pill').textContent = 'OFFLINE';
  document.getElementById('send-btn').disabled = true;
  document.getElementById('cmp-btn').disabled = true;
  document.getElementById('power-btn').disabled = true;
  document.getElementById('shutdown-btn').disabled = true;
  appendMsg('assistant', 'Server stopped cleanly and all GPU/RAM resources were freed. You can close this browser tab.');
}

async function runLiveCompare() {
  if (isBusy) return;
  const prompt = document.getElementById('cmp-prompt').value.trim();
  const maxTok = Number(document.getElementById('cmp-max').value || 64);
  if (!prompt) return;

  isBusy = true;
  document.getElementById('cmp-btn').disabled = true;
  document.getElementById('cmp-status').textContent =
    'Unloading chat engine -> running Regular OLMoE -> running PreGate -> reloading chat engine...';

  try {
    const resp = await fetch('/api/compare', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        prompt,
        k: Number(document.getElementById('k-select').value || 16),
        max_new_tokens: maxTok,
      }),
    });
    const res = await resp.json();
    if (res.error) throw new Error(res.error);

    document.getElementById('cmp-live-results').style.display = 'block';
    document.getElementById('cmp-parity-title').textContent =
      `Live Output Comparison — Token Parity: ${res.parity_matched}/${res.parity_total} (${res.parity_pct.toFixed(2)}%) | VRAM Saved: ${res.vram_saved_gib.toFixed(2)} GiB (${res.vram_saved_pct.toFixed(1)}%)`;
    document.getElementById('cmp-out-reg').textContent = res.regular.reply.trim();
    document.getElementById('cmp-out-pg').textContent = res.pregate.reply.trim();
    const r = res.regular;
    const p = res.pregate;
    document.getElementById('cmp-live-table').innerHTML = `
      <tr><th>Metric</th><th>Regular OLMoE (Full VRAM)</th><th>${p.mode}</th></tr>
      <tr><td>Peak VRAM Allocated (GiB)</td><td>${r.peak_alloc_gib.toFixed(2)}</td><td>${p.peak_alloc_gib.toFixed(2)}</td></tr>
      <tr><td>Peak VRAM Reserved (GiB)</td><td>${r.peak_res_gib.toFixed(2)}</td><td>${p.peak_res_gib.toFixed(2)} (-${res.vram_saved_pct.toFixed(1)}%)</td></tr>
      <tr><td>Pinned DDR5 Pool (GiB)</td><td>${r.pinned_gib.toFixed(2)}</td><td>${p.pinned_gib.toFixed(2)}</td></tr>
      <tr><td>Process Host RSS (GiB)</td><td>${r.proc_rss_gib.toFixed(2)}</td><td>${p.proc_rss_gib.toFixed(2)}</td></tr>
      <tr><td>Decode Cache Hit Rate</td><td>${r.decode_hit_pct.toFixed(2)}%</td><td>${p.decode_hit_pct.toFixed(2)}%</td></tr>
      <tr><td>Deep L13-15 Hit Rate</td><td>${r.deep_hit_pct.toFixed(2)}%</td><td>${p.deep_hit_pct.toFixed(2)}%</td></tr>
      <tr><td>Exposed PCIe Stall (ms/tok)</td><td>${r.exposed_stall_ms_tok.toFixed(2)}</td><td>${p.exposed_stall_ms_tok.toFixed(2)}</td></tr>
      <tr><td>Throughput (tok/s)</td><td>${r.tok_s.toFixed(2)}</td><td>${p.tok_s.toFixed(2)}</td></tr>
    `;
    document.getElementById('cmp-status').textContent = 'Comparison complete. Interactive PreGate chat engine is ready.';
  } catch (e) {
    document.getElementById('cmp-status').textContent = 'Comparison failed: ' + e.message;
  } finally {
    isBusy = false;
    pollStatus();
  }
}

document.getElementById('prompt-input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendChat();
  }
});

async function pollStatus() {
  try {
    const r = await fetch('/api/status');
    const data = await r.json();
    updateGlobalStatus(data);
    if (data.status === 'loading') setTimeout(pollStatus, 1000);
  } catch (e) {
    setTimeout(pollStatus, 1500);
  }
}
pollStatus();
</script>
</body>
</html>
"""


def make_handler(state: EngineState) -> type[BaseHTTPRequestHandler]:
    class PreGateHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep terminal output clean

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/status":
                self._send_json(200, state.snapshot())
                return

            if parsed.path.startswith("/assets/"):
                fname = os.path.basename(parsed.path)
                allowed_imgs = (
                    "pregate_benchmark_results.png",
                    "pregate_benchmark_results_instruct.png",
                    "scout_training_metrics.png",
                    "scout_training_metrics_instruct.png",
                )
                if fname not in allowed_imgs:
                    self.send_error(404)
                    return
                fpath = os.path.join(ASSETS_DIR, fname)
                if not os.path.exists(fpath) and fname.endswith("_instruct.png"):
                    fpath = os.path.join(ASSETS_DIR, fname.replace("_instruct.png", ".png"))
                if not os.path.exists(fpath):
                    self.send_error(404)
                    return
                with open(fpath, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/reset":
                state.history.clear()
                self._send_json(200, {"ok": True})
                return

            if parsed.path == "/api/unload":
                state.unload()
                self._send_json(200, state.snapshot())
                return

            if parsed.path == "/api/shutdown":
                self._send_json(200, {"ok": True})
                srv = self.server
                def _stop() -> None:
                    time.sleep(0.15)
                    state.unload()
                    srv.shutdown()
                    srv.server_close()
                    os._exit(0)
                threading.Thread(target=_stop, daemon=True).start()
                return

            if parsed.path == "/api/reload":
                req = self._read_json()
                new_k = int(req.get("k", state.k_slots))
                new_model = str(req.get("model", state.model_key))
                new_transport = str(req.get("transport", state.transport))
                if new_k not in (8, 12, 16, 24):
                    self._send_json(400, {"error": "Unsupported K"})
                    return
                if new_model not in ("base", "instruct"):
                    self._send_json(400, {"error": "Unsupported model"})
                    return
                if new_transport not in ("bf16", "int8"):
                    self._send_json(400, {"error": "Unsupported transport"})
                    return
                state.load(new_k, model_key=new_model, transport=new_transport)
                self._send_json(200, state.snapshot())
                return

            if parsed.path == "/api/compare":
                req = self._read_json()
                prompt = str(req.get("prompt", "")).strip()
                k_slots = int(req.get("k", state.k_slots))
                max_tok = int(req.get("max_new_tokens", 64))
                if not prompt:
                    self._send_json(400, {"error": "Prompt is required"})
                    return

                with state.lock:
                    try:
                        state.status = "comparing"
                        state._unload_unlocked()
                        reg = chat_mod._spawn_compare_worker(
                            "regular", prompt, k_slots, max_tok, model_key=state.model_key, transport=state.transport, use_pack_cache=state.use_pack_cache
                        )
                        pg = chat_mod._spawn_compare_worker(
                            "pregate", prompt, k_slots, max_tok, model_key=state.model_key, transport=state.transport, use_pack_cache=state.use_pack_cache
                        )
                        reg_toks = reg["token_ids"]
                        pg_toks = pg["token_ids"]
                        n_cmp = min(len(reg_toks), len(pg_toks))
                        matches = sum(1 for i in range(n_cmp) if reg_toks[i] == pg_toks[i])
                        vram_saved = reg["peak_res_gib"] - pg["peak_res_gib"]
                        vram_saved_pct = 100.0 * vram_saved / max(reg["peak_res_gib"], 1e-6)
                        payload = {
                            "regular": reg,
                            "pregate": pg,
                            "parity_matched": matches,
                            "parity_total": n_cmp,
                            "parity_pct": 100.0 * matches / max(1, n_cmp),
                            "vram_saved_gib": vram_saved,
                            "vram_saved_pct": vram_saved_pct,
                        }
                    finally:
                        state._load_unlocked(k_slots)
                self._send_json(200, payload)
                return

            if parsed.path == "/api/chat":
                req = self._read_json()
                user_msg = str(req.get("message", "")).strip()
                raw_mode = bool(req.get("raw_mode", False))
                max_tok = int(req.get("max_new_tokens", 2048))
                temp = float(req.get("temp", 0.0))
                req_history = req.get("history", [])
                history = [(str(u), str(a)) for u, a in req_history]

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def _emit(evt: str, data: dict[str, Any]) -> None:
                    line = f"event: {evt}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()

                if not user_msg:
                    _emit("error", {"error": "Empty message"})
                    return

                with state.lock:
                    if state.status != "ready" or state.model is None or state.tokenizer is None:
                        _emit("error", {"error": f"Engine not ready ({state.status})"})
                        return
                    try:
                        prompt_text = chat_mod.format_chat_prompt(
                            history,
                            user_msg,
                            raw_mode=raw_mode,
                            tokenizer=state.tokenizer,
                            model_key=state.model_key,
                        )
                        enc = state.tokenizer(
                            prompt_text,
                            add_special_tokens=(state.model_key != "instruct" or raw_mode),
                            return_tensors="pt",
                        )
                        input_ids = enc["input_ids"].to(state.device)
                        attention_mask = enc["attention_mask"].to(state.device)
                        prompt_len = input_ids.shape[1]

                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        state.coordinator.telemetry = eng.RuntimeTelemetry()
                        state.tracker.reset()

                        streamer = TextIteratorStreamer(
                            state.tokenizer,
                            skip_prompt=True,
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=False,
                        )
                        detailed = True if state.model_key == "instruct" else chat_mod.wants_detailed_reply(user_msg)
                        effective_max = max_tok if detailed else min(max_tok, 96)
                        max_ctx = getattr(state.model.config, "max_position_embeddings", 4096)
                        safe_max_new = max(64, min(effective_max, max_ctx - prompt_len - 16))
                        stop_markers = ["<|user|>", "<|system|>"] if state.model_key == "instruct" else chat_mod.STOP_MARKERS
                        stop_crit = (
                            StoppingCriteriaList(
                                [
                                    chat_mod.TailStopCriteria(
                                        state.tokenizer,
                                        prompt_len,
                                        stop_markers,
                                        stop_on_blank_line=(not detailed and state.model_key != "instruct"),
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
                            "pad_token_id": state.tokenizer.eos_token_id,
                            "repetition_penalty": 1.10 if state.model_key == "instruct" else 1.08,
                            "no_repeat_ngram_size": 8 if state.model_key == "instruct" else 6,
                            "streamer": streamer,
                            "stopping_criteria": stop_crit,
                        }
                        if temp > 0.0:
                            gen_kwargs["do_sample"] = True
                            gen_kwargs["temperature"] = temp
                            gen_kwargs["top_p"] = 0.9
                            gen_kwargs["top_k"] = 50
                        else:
                            gen_kwargs["do_sample"] = False

                        out_holder: dict[str, Any] = {}

                        def _run() -> None:
                            with torch.inference_mode():
                                out_holder["out"] = state.model.generate(**gen_kwargs)

                        t0 = time.perf_counter()
                        th = threading.Thread(target=_run)
                        th.start()

                        pending = ""
                        stop_hit = False
                        active_markers = (
                            []
                            if raw_mode
                            else (["\n\n\n\n", "<|user|>", "<|system|>"] if state.model_key == "instruct" else ["\n\n\n\n"] + list(chat_mod.STOP_MARKERS) + ([] if detailed else ["\n\n"]))
                        )
                        for chunk in streamer:
                            if not chunk or stop_hit:
                                continue
                            pending += chunk
                            for marker in active_markers:
                                if marker in pending:
                                    head = pending.split(marker, 1)[0]
                                    if head:
                                        _emit("token", {"text": head})
                                    pending = ""
                                    stop_hit = True
                                    break
                            if not stop_hit and len(pending) > 16:
                                emit_part = pending[:-16]
                                pending = pending[-16:]
                                if emit_part:
                                    _emit("token", {"text": emit_part})
                        if pending and not stop_hit:
                            _emit("token", {"text": pending})
                        th.join()
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - t0

                        out_ids = out_holder["out"]
                        gen_toks = int(out_ids.shape[1] - prompt_len)
                        full_reply = state.tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True)
                        if not raw_mode and state.model_key != "instruct":
                            for marker in chat_mod.STOP_MARKERS:
                                if marker in full_reply:
                                    full_reply = full_reply.split(marker, 1)[0]
                            if not detailed and "\n\n" in full_reply:
                                first_para = full_reply.split("\n\n", 1)[0].strip()
                                if len(first_para) >= 12:
                                    full_reply = first_para
                        full_reply = full_reply.strip()

                        stats = chat_mod.summarize_turn_telemetry(
                            coordinator=state.coordinator,
                            vram_cache=state.vram_cache,
                            pinned_pool=state.pinned_pool,
                            tracker=state.tracker,
                            gen_tokens=gen_toks,
                            elapsed_sec=elapsed,
                            offloaded_layers=eng.OFFLOADED_LAYERS,
                        )
                        state.last_stats = stats
                        _emit("done", {"reply": full_reply, "stats": stats})
                    except Exception as exc:
                        _emit("error", {"error": str(exc)})
                return

            self.send_error(404)

    return PreGateHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="PreGate Local Web UI")
    parser.add_argument("--model", type=str, default="auto", choices=["auto", "base", "instruct"], help="Model variant")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=7860, help="Bind port")
    parser.add_argument("--k", type=int, default=16, help="Initial hot VRAM cache slots/layer")
    parser.add_argument("--transport", type=str, default="bf16", choices=["bf16", "int8"], help="Offloaded expert transport")
    parser.add_argument("--no-pack", action="store_true", help="Disable pre-packed cold-start cache files")
    args = parser.parse_args()

    state = EngineState(
        initial_k=args.k,
        initial_model=args.model,
        initial_transport=args.transport,
        use_pack_cache=not args.no_pack,
    )
    loader_thread = threading.Thread(target=state.load, args=(args.k, state.model_key, state.transport), daemon=True)
    loader_thread.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"PreGate Studio UI running at http://{args.host}:{args.port} (loading {state.model_key}, {args.transport}, K={args.k} in background...)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down PreGate Studio UI.")
        server.shutdown()


if __name__ == "__main__":
    main()

"""
Stage 3: PreGate Asynchronous Dual-Stream MoE Offloading & Prefetching Engine.

Implements the 3-Stage Lookahead Cascade runtime around allenai/OLMoE-1B-7B-0924 on RTX 5080:
  - AI #1 (Main Brain): Layers 0-1 + attention/norms/routers resident in VRAM;
    Layers 2-15 expert weights (64 experts/layer) stored in page-locked pinned DDR5 RAM.
  - AI #2 (ScoutNet @ Layer 1): Forward hook (~0.08 ms) predicts Layers 2-15 experts and
    queues immediate sliding-horizon async non_blocking=True H2D DMA copies on prefetch_stream.
  - AI #2.5 (MidGuard @ Layer 6) & AI #3 (DriftGuard @ Layer 11): Micro-refiners monitor
    hidden-state cosine drift cos_sim(h_1, h_L) and refine deep-layer manifests 2 layers early.

Outputs / Caches:
  - drift_guard.pt  : Trained Layer 6 MidGuard + Layer 11 DriftGuard cascade checkpoints
  - baseline_refs.pt: Unmodified OLMoE baseline VRAM & 5-prompt greedy reference outputs
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass, field
import gc
import json
import os
import subprocess
import sys
import time
from typing import Any

from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.olmoe.modeling_olmoe import OlmoeRotaryEmbedding
from transformers.utils import cached_file


MODEL_PRESETS = {
    "base": "allenai/OLMoE-1B-7B-0924",
    "instruct": "allenai/OLMoE-1B-7B-0924-Instruct",
}

MODEL_ID = MODEL_PRESETS["base"]
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINTS_DIR = os.path.join(REPO_ROOT, "checkpoints")
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
SCOUT_CKPT_PATH = os.path.join(CHECKPOINTS_DIR, "scout_net.pt")
DATASET_PATH = os.path.join(CHECKPOINTS_DIR, "scout_dataset.pt")
DRIFT_CKPT_PATH = os.path.join(CHECKPOINTS_DIR, "drift_guard.pt")
BASELINE_REF_PATH = os.path.join(CHECKPOINTS_DIR, "baseline_refs.pt")


def cached_file_fast(repo_id: str, filename: str) -> str:
    """Resolve local HF snapshot without network retry stalls when already cached."""
    try:
        return cached_file(repo_id, filename, local_files_only=True)
    except Exception:
        return cached_file(repo_id, filename)


def load_pretrained_fast(loader_cls: Any, repo_id: str, **kwargs: Any) -> Any:
    """Load config/tokenizer/model from local cache first, falling back to Hub only if missing."""
    try:
        return loader_cls.from_pretrained(repo_id, local_files_only=True, **kwargs)
    except Exception:
        return loader_cls.from_pretrained(repo_id, **kwargs)


def configure_model_variant(model_key: str) -> str:
    """Switch active model preset ('base' or 'instruct') and checkpoint directory cleanly."""
    global MODEL_ID, CHECKPOINTS_DIR, SCOUT_CKPT_PATH, DATASET_PATH, DRIFT_CKPT_PATH, BASELINE_REF_PATH
    key = model_key.lower()
    if key not in MODEL_PRESETS:
        raise ValueError(f"Unknown model variant '{model_key}'. Choose from {list(MODEL_PRESETS)}.")
    MODEL_ID = MODEL_PRESETS[key]
    CHECKPOINTS_DIR = os.path.join(REPO_ROOT, "checkpoints") if key == "base" else os.path.join(REPO_ROOT, "checkpoints", key)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    SCOUT_CKPT_PATH = os.path.join(CHECKPOINTS_DIR, "scout_net.pt")
    DATASET_PATH = os.path.join(CHECKPOINTS_DIR, "scout_dataset.pt")
    DRIFT_CKPT_PATH = os.path.join(CHECKPOINTS_DIR, "drift_guard.pt")
    BASELINE_REF_PATH = os.path.join(CHECKPOINTS_DIR, "baseline_refs.pt")
    return MODEL_ID

RESIDENT_LAYERS = [0, 1]
OFFLOADED_LAYERS = list(range(2, 16))  # Layers 2..15 (14 layers)
SCOUT_INPUT_LAYER = 1
MID_GUARD_LAYER = 6
MID_TARGET_LAYERS = list(range(8, 16))  # Layers 8..15 refined at Layer 6
DRIFT_GUARD_LAYER = 11
DRIFT_TARGET_LAYERS = [13, 14, 15]     # Deepest 3 layers refined at Layer 11
NUM_EXPERTS = 64
TOP_K_ACTIVE = 8
CACHE_SLOTS_PER_LAYER = 16
PREFETCH_HORIZON = 2
PREFETCH_MAX_K = 10
PREFETCH_PROB_THRESH = 0.38
TRANSPORT_DEFAULT = "bf16"
STAGE_CHUNK = 2
MAX_NEW_TOKENS = 64

TEST_PROMPTS = [
    "Explain in clear engineering terms why page-locked pinned host memory enables asynchronous PCIe DMA transfers to a GPU:",
    "Write a Python function using binary search to find the lower bound index in a sorted list, then analyze its time complexity:\n```python\n",
    "Let A be a real symmetric matrix. Prove carefully that eigenvectors corresponding to distinct eigenvalues of A are orthogonal:\nProof:",
    "Through the cracked porthole of the orbital observatory, the station engineer noticed a faint amber beacon blinking across the dark lunar mare,",
    "Compare Mixture-of-Experts (MoE) Transformer inference against dense models in terms of arithmetic intensity, memory bandwidth, and KV cache sizing:",
]


# ==============================================================================
# AI #2 (ScoutNet) & AI #3 (DriftGuard) Model Definitions
# ==============================================================================

class ScoutNet(nn.Module):
    """Lookahead expert predictor supporting GELU bottleneck + linear skip ('wide_skip') or 'mlp'."""

    def __init__(
        self,
        input_dim: int = 2048,
        hidden_dim: int = 640,
        num_layers: int = 14,
        num_experts: int = 64,
        dropout: float = 0.25,
        skip_scale: float = 0.5,
        arch: str = "wide_skip",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.dropout = dropout
        self.skip_scale = skip_scale
        self.arch = arch

        if arch == "mlp":
            self.net = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_layers * num_experts),
            )
        else:
            self.norm = nn.LayerNorm(input_dim)
            self.fc1 = nn.Linear(input_dim, hidden_dim)
            self.drop = nn.Dropout(dropout)
            self.fc2 = nn.Linear(hidden_dim, num_layers * num_experts)
            self.skip = nn.Linear(input_dim, num_layers * num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.arch == "mlp":
            return self.net(x).view(-1, self.num_layers, self.num_experts)
        xn = self.norm(x)
        h = F.gelu(self.fc1(xn))
        out = self.fc2(self.drop(h)) + self.skip_scale * self.skip(self.drop(xn))
        return out.view(-1, self.num_layers, self.num_experts)


class DriftGuard(ScoutNet):
    """
    AI #2.5 / AI #3: Cascade micro-refiner attached at intermediate transformer layers
    whenever hidden-state cosine similarity cos_sim(h_scout, h_tap) signals representation drift.
    """

    def __init__(
        self,
        input_dim: int = 2048,
        hidden_dim: int = 384,
        num_layers: int = 3,
        num_experts: int = 64,
        dropout: float = 0.20,
        skip_scale: float = 0.5,
        arch: str = "wide_skip",
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_experts=num_experts,
            dropout=dropout,
            skip_scale=skip_scale,
            arch=arch,
        )


def build_predictor_from_config(cfg: dict[str, Any], default_layers: int, default_hidden: int = 384) -> DriftGuard:
    """Instantiate a ScoutNet/Guard predictor cleanly from a saved checkpoint config dict."""
    return DriftGuard(
        input_dim=int(cfg.get("input_dim", 2048)),
        hidden_dim=int(cfg.get("hidden_dim", default_hidden)),
        num_layers=int(cfg.get("num_layers", default_layers)),
        num_experts=int(cfg.get("num_experts", NUM_EXPERTS)),
        dropout=float(cfg.get("dropout", 0.20)),
        skip_scale=float(cfg.get("skip_scale", 0.5)),
        arch=str(cfg.get("arch", "mlp")),
    )


# ==============================================================================
# Pinned DDR5 Host Warehouse & VRAM Hot-Cache Manager
# ==============================================================================

class PinnedExpertPool:
    """
    Stores all 64 experts of offloaded layers in page-locked (pinned) DDR5 RAM.
    Supports:
      - transport="int8": Symmetric per-row INT8 + bfloat16 row scales packed into
        one contiguous [64, packed_bytes] uint8 slice (6.01 MiB/expert; ~5.26 GiB
        for 14 layers -> 50% lower PCIe transfer volume & host commit).
      - transport="bf16": Contiguous [64, 3*inter, hidden] bfloat16 (12.00 MiB/expert).
    """

    def __init__(
        self,
        transport: str = TRANSPORT_DEFAULT,
        hidden_dim: int = 2048,
        inter_dim: int = 1024,
    ) -> None:
        if transport not in ("int8", "bf16"):
            raise ValueError(f"Unsupported transport '{transport}'. Choose 'int8' or 'bf16'.")
        self.transport = transport
        self.hidden_dim = hidden_dim
        self.inter_dim = inter_dim
        self.gu_bytes = 2 * inter_dim * hidden_dim
        self.dn_bytes = hidden_dim * inter_dim
        self.sc_gu_bytes = 2 * inter_dim * 2
        self.sc_dn_bytes = hidden_dim * 2
        self.expert_packed_bytes = self.gu_bytes + self.dn_bytes + self.sc_gu_bytes + self.sc_dn_bytes
        self.packed: dict[int, torch.Tensor] = {}
        self.total_bytes: int = 0

    def register_packed_layer(self, layer_idx: int, packed_pinned: torch.Tensor) -> None:
        assert packed_pinned[0].is_contiguous()
        self.packed[layer_idx] = packed_pinned
        self.total_bytes += packed_pinned.numel() * packed_pinned.element_size()

    def write_quantized_proj(
        self,
        layer_idx: int,
        expert_id: int,
        proj_name: str,
        tensor_cpu: torch.Tensor,
    ) -> None:
        """Quantize one expert projection tensor row-wise to INT8 + BF16 scales into pinned RAM."""
        dst = self.packed[layer_idx][expert_id]
        w_f = tensor_cpu.float()
        sc = (w_f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
        q = torch.round(w_f / sc).clamp(-127, 127).to(torch.int8)
        q_u8 = q.contiguous().view(torch.uint8).reshape(-1)
        sc_u8 = sc.to(torch.bfloat16).contiguous().view(torch.uint8).reshape(-1)

        half_gu = self.inter_dim * self.hidden_dim
        half_sc = self.inter_dim * 2
        if proj_name == "gate_proj":
            dst[:half_gu].copy_(q_u8)
            off_sc = self.gu_bytes + self.dn_bytes
            dst[off_sc : off_sc + half_sc].copy_(sc_u8)
        elif proj_name == "up_proj":
            dst[half_gu : self.gu_bytes].copy_(q_u8)
            off_sc = self.gu_bytes + self.dn_bytes + half_sc
            dst[off_sc : off_sc + half_sc].copy_(sc_u8)
        elif proj_name == "down_proj":
            dst[self.gu_bytes : self.gu_bytes + self.dn_bytes].copy_(q_u8)
            off_sc = self.gu_bytes + self.dn_bytes + self.sc_gu_bytes
            dst[off_sc : off_sc + self.sc_dn_bytes].copy_(sc_u8)

    def get_expert_tensor(self, layer_idx: int, expert_id: int) -> torch.Tensor:
        return self.packed[layer_idx][expert_id]


@dataclass
class StreamStagingBuffers:
    """Reusable per-stream GPU scratch buffers for vectorized INT8 DMA -> BF16 dequant."""

    stage_u8: torch.Tensor
    tmp_bf16: torch.Tensor

    @property
    def buffer_bytes(self) -> int:
        return (
            self.stage_u8.numel() * self.stage_u8.element_size()
            + self.tmp_bf16.numel() * self.tmp_bf16.element_size()
        )


class LayerSlotCache:
    """
    Fixed-capacity GPU expert cache using 2-tier Segmented LRU (SLRU) + O(1) lookup.
    Splits K slots between a hit-promoted `protected_lru` hot spine (never evicted by
    speculative prefetches) and a `probation_lru` dynamic window for new arrivals.
    Stores separate contiguous [K, 2*inter, hidden] and [K, hidden, inter] VRAM
    buffers so decode runs via batched_mm (torch.bmm) and prefill via F.grouped_mm.
    """

    def __init__(
        self,
        layer_idx: int,
        capacity: int,
        hidden_dim: int,
        intermediate_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.layer_idx = layer_idx
        self.capacity = capacity
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.device = device
        self.protected_cap = max(1, capacity // 2) if capacity >= 4 else 0
        self.gate_up_buf = torch.empty((capacity, 2 * intermediate_dim, hidden_dim), device=device, dtype=dtype)
        self.down_buf = torch.empty((capacity, hidden_dim, intermediate_dim), device=device, dtype=dtype)

        # Master map expert_id -> slot_idx; recency maintained across SLRU segments
        self.expert_to_slot: OrderedDict[int, int] = OrderedDict()
        self.protected_lru: OrderedDict[int, int] = OrderedDict()
        self.probation_lru: OrderedDict[int, int] = OrderedDict()
        self.free_slots: list[int] = list(range(capacity - 1, -1, -1))

    @property
    def buffer_bytes(self) -> int:
        return (
            self.gate_up_buf.numel() * self.gate_up_buf.element_size()
            + self.down_buf.numel() * self.down_buf.element_size()
        )

    def reset(self) -> None:
        self.expert_to_slot.clear()
        self.protected_lru.clear()
        self.probation_lru.clear()
        self.free_slots = list(range(self.capacity - 1, -1, -1))

    def get_slot_weights(self, slot: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.gate_up_buf[slot], self.down_buf[slot]

    def contains(self, expert_id: int) -> bool:
        return expert_id in self.expert_to_slot

    def touch_probation(self, expert_id: int) -> int:
        """Refresh recency without promoting speculative hits into the protected hot spine."""
        slot = self.expert_to_slot[expert_id]
        self.expert_to_slot.move_to_end(expert_id)
        if expert_id in self.protected_lru:
            self.protected_lru.move_to_end(expert_id)
        elif expert_id in self.probation_lru:
            self.probation_lru.move_to_end(expert_id)
        return slot

    def get_slot(self, expert_id: int, promote: bool = True) -> int:
        slot = self.expert_to_slot[expert_id]
        self.expert_to_slot.move_to_end(expert_id)
        if expert_id in self.protected_lru:
            self.protected_lru.move_to_end(expert_id)
        elif expert_id in self.probation_lru:
            if promote and self.protected_cap > 0:
                self.probation_lru.pop(expert_id)
                self.protected_lru[expert_id] = slot
                while len(self.protected_lru) > self.protected_cap:
                    demoted_id, demoted_slot = self.protected_lru.popitem(last=False)
                    self.probation_lru[demoted_id] = demoted_slot
            else:
                self.probation_lru.move_to_end(expert_id)
        return slot

    def _copy_expert_into_slot(
        self,
        slot: int,
        expert_id: int,
        pinned_pool: PinnedExpertPool,
        stream: torch.cuda.Stream,
        staging: StreamStagingBuffers | None = None,
    ) -> None:
        self._copy_experts_batch_into_slots([slot], [expert_id], pinned_pool, stream, staging=staging)

    def _copy_experts_batch_into_slots(
        self,
        slots: list[int],
        expert_ids: list[int],
        pinned_pool: PinnedExpertPool,
        stream: torch.cuda.Stream,
        staging: StreamStagingBuffers | None = None,
    ) -> None:
        if not slots:
            return
        if pinned_pool.transport == "bf16":
            with torch.cuda.stream(stream):
                for slot, eid in zip(slots, expert_ids):
                    src = pinned_pool.get_expert_tensor(self.layer_idx, eid)
                    src_gu = src[: 2 * self.intermediate_dim, :]
                    src_dn = src[2 * self.intermediate_dim :, :].view(self.hidden_dim, self.intermediate_dim)
                    self.gate_up_buf[slot].copy_(src_gu, non_blocking=True)
                    self.down_buf[slot].copy_(src_dn, non_blocking=True)
            return

        assert staging is not None, "INT8 transport requires StreamStagingBuffers."
        max_chunk = staging.stage_u8.shape[0]
        gu_b = pinned_pool.gu_bytes
        dn_b = pinned_pool.dn_bytes
        sc_gu_b = pinned_pool.sc_gu_bytes
        n_inter = self.intermediate_dim
        n_hidden = self.hidden_dim

        with torch.cuda.stream(stream):
            for s_idx in range(0, len(slots), max_chunk):
                c_slots = slots[s_idx : s_idx + max_chunk]
                c_eids = expert_ids[s_idx : s_idx + max_chunk]
                n = len(c_slots)
                for i, eid in enumerate(c_eids):
                    staging.stage_u8[i].copy_(pinned_pool.get_expert_tensor(self.layer_idx, eid), non_blocking=True)

                sb = staging.stage_u8[:n]
                q_gu = sb[:, :gu_b].view(torch.int8).view(n, 2 * n_inter, n_hidden)
                q_dn = sb[:, gu_b : gu_b + dn_b].view(torch.int8).view(n, n_hidden, n_inter)
                sc_gu = sb[:, gu_b + dn_b : gu_b + dn_b + sc_gu_b].view(torch.bfloat16).view(n, 2 * n_inter, 1)
                sc_dn = sb[:, gu_b + dn_b + sc_gu_b :].view(torch.bfloat16).view(n, n_hidden, 1)

                tmp_gu = staging.tmp_bf16[:n]
                tmp_dn = staging.tmp_bf16.view(-1)[: n * n_hidden * n_inter].view(n, n_hidden, n_inter)
                if n == 1:
                    slot = c_slots[0]
                    tmp_gu.copy_(q_gu)
                    torch.mul(tmp_gu[0], sc_gu[0], out=self.gate_up_buf[slot])
                    tmp_dn.copy_(q_dn)
                    torch.mul(tmp_dn[0], sc_dn[0], out=self.down_buf[slot])
                else:
                    slots_t = torch.tensor(c_slots, device=self.device, dtype=torch.long)
                    tmp_gu.copy_(q_gu)
                    tmp_gu.mul_(sc_gu)
                    self.gate_up_buf.index_copy_(0, slots_t, tmp_gu)
                    tmp_dn.copy_(q_dn)
                    tmp_dn.mul_(sc_dn)
                    self.down_buf.index_copy_(0, slots_t, tmp_dn)

    def _allocate_or_evict_slot(
        self,
        expert_id: int,
        protected: set[int] | None = None,
        is_speculative: bool = False,
        promote_new: bool = False,
    ) -> int:
        if expert_id in self.expert_to_slot:
            return self.touch_probation(expert_id) if is_speculative else self.get_slot(expert_id)

        if self.free_slots:
            if not self.expert_to_slot and (self.protected_lru or self.probation_lru):
                self.protected_lru.clear()
                self.probation_lru.clear()
            slot = self.free_slots.pop()
            self.expert_to_slot[expert_id] = slot
            if promote_new and self.protected_cap > len(self.protected_lru):
                self.protected_lru[expert_id] = slot
            else:
                self.probation_lru[expert_id] = slot
            return slot

        protected_set = protected or set()
        evict_id: int | None = None
        evict_from_protected = False
        for candidate_id in self.probation_lru:
            if candidate_id not in protected_set:
                evict_id = candidate_id
                break
        if evict_id is None:
            if is_speculative:
                # Never allow speculative prefetching to evict a promoted hot spine expert
                return -1
            for candidate_id in self.protected_lru:
                if candidate_id not in protected_set:
                    evict_id = candidate_id
                    evict_from_protected = True
                    break
        if evict_id is None:
            evict_id = next(iter(self.probation_lru or self.expert_to_slot))
            evict_from_protected = evict_id in self.protected_lru

        slot = self.expert_to_slot.pop(evict_id)
        if evict_from_protected:
            self.protected_lru.pop(evict_id, None)
        else:
            self.probation_lru.pop(evict_id, None)

        self.expert_to_slot[expert_id] = slot
        self.probation_lru[expert_id] = slot
        return slot

    def ensure_expert(
        self,
        expert_id: int,
        pinned_pool: PinnedExpertPool,
        stream: torch.cuda.Stream,
        protected: set[int] | None = None,
        staging: StreamStagingBuffers | None = None,
    ) -> tuple[int, bool]:
        if expert_id in self.expert_to_slot:
            return self.get_slot(expert_id), True

        slot = self._allocate_or_evict_slot(expert_id, protected=protected, is_speculative=False)
        self._copy_expert_into_slot(slot, expert_id, pinned_pool, stream, staging=staging)
        return slot, False

    def ensure_experts_batch(
        self,
        expert_ids: list[int],
        pinned_pool: PinnedExpertPool,
        stream: torch.cuda.Stream,
        protected: set[int] | None = None,
        staging: StreamStagingBuffers | None = None,
        protect_hot_spine: bool = False,
    ) -> list[int]:
        """Allocate/evict slots for missing experts and load them in one batched DMA burst."""
        miss_slots: list[int] = []
        miss_eids: list[int] = []
        for eid in expert_ids:
            if eid in self.expert_to_slot:
                self.get_slot(eid)
            else:
                slot = self._allocate_or_evict_slot(
                    eid,
                    protected=protected,
                    is_speculative=protect_hot_spine,
                )
                if slot < 0 and protect_hot_spine:
                    slot = self._allocate_or_evict_slot(eid, protected=protected, is_speculative=False)
                miss_slots.append(slot)
                miss_eids.append(eid)
        if miss_slots:
            self._copy_experts_batch_into_slots(miss_slots, miss_eids, pinned_pool, stream, staging=staging)
        return miss_slots

    def ensure_expert_belady(
        self,
        expert_id: int,
        future_experts: list[int],
        pinned_pool: PinnedExpertPool,
        stream: torch.cuda.Stream,
    ) -> int:
        if expert_id in self.expert_to_slot:
            return self.get_slot(expert_id, promote=False)

        if self.free_slots:
            slot = self.free_slots.pop()
            self.expert_to_slot[expert_id] = slot
            self.probation_lru[expert_id] = slot
        else:
            next_use = {}
            for pos, future_eid in enumerate(future_experts):
                if future_eid not in next_use:
                    next_use[future_eid] = pos
            candidates = list(self.probation_lru.keys()) if self.probation_lru else list(self.expert_to_slot.keys())
            evict_id = max(candidates, key=lambda cid: next_use.get(cid, float("inf")))
            slot = self.expert_to_slot.pop(evict_id)
            self.probation_lru.pop(evict_id, None)
            self.protected_lru.pop(evict_id, None)
            self.expert_to_slot[expert_id] = slot
            self.probation_lru[expert_id] = slot

        self._copy_expert_into_slot(slot, expert_id, pinned_pool, stream)
        return slot


class VRAMExpertCache:
    """Manages per-layer LayerSlotCache instances and stream-isolated INT8 staging buffers."""

    def __init__(
        self,
        layers: list[int],
        capacity: int = CACHE_SLOTS_PER_LAYER,
        hidden_dim: int = 2048,
        intermediate_dim: int = 1024,
        device: torch.device | None = None,
        transport: str = TRANSPORT_DEFAULT,
    ) -> None:
        dev = device or torch.device("cuda")
        self.capacity = capacity
        self.transport = transport
        self.caches: dict[int, LayerSlotCache] = {
            layer_idx: LayerSlotCache(layer_idx, capacity, hidden_dim, intermediate_dim, dev)
            for layer_idx in layers
        }
        self.prefetch_staging: StreamStagingBuffers | None = None
        self.compute_staging: StreamStagingBuffers | None = None
        if transport == "int8":
            packed_bytes = (
                2 * intermediate_dim * hidden_dim
                + hidden_dim * intermediate_dim
                + 2 * intermediate_dim * 2
                + hidden_dim * 2
            )
            self.prefetch_staging = StreamStagingBuffers(
                stage_u8=torch.empty((STAGE_CHUNK, packed_bytes), device=dev, dtype=torch.uint8),
                tmp_bf16=torch.empty((STAGE_CHUNK, 2 * intermediate_dim, hidden_dim), device=dev, dtype=torch.bfloat16),
            )
            self.compute_staging = StreamStagingBuffers(
                stage_u8=torch.empty((STAGE_CHUNK, packed_bytes), device=dev, dtype=torch.uint8),
                tmp_bf16=torch.empty((STAGE_CHUNK, 2 * intermediate_dim, hidden_dim), device=dev, dtype=torch.bfloat16),
            )

    @property
    def total_bytes(self) -> int:
        base = sum(c.buffer_bytes for c in self.caches.values())
        if self.prefetch_staging is not None:
            base += self.prefetch_staging.buffer_bytes
        if self.compute_staging is not None:
            base += self.compute_staging.buffer_bytes
        return base

    def prefetch_layer(
        self,
        layer_idx: int,
        expert_ids: list[int],
        pinned_pool: PinnedExpertPool,
        stream: torch.cuda.Stream,
        speculative: bool = False,
    ) -> int:
        cache = self.caches[layer_idx]
        target_ids = expert_ids[: self.capacity]
        protected = set(target_ids)

        misses: list[int] = []
        for eid in target_ids:
            if cache.contains(eid):
                if speculative:
                    cache.touch_probation(eid)
                else:
                    cache.get_slot(eid, promote=True)
            else:
                misses.append(eid)

        miss_slots: list[int] = []
        miss_eids: list[int] = []
        for eid in misses:
            slot = cache._allocate_or_evict_slot(
                eid,
                protected=protected,
                is_speculative=speculative,
                promote_new=(not speculative),
            )
            if slot < 0:
                break
            miss_slots.append(slot)
            miss_eids.append(eid)

        if miss_slots:
            cache._copy_experts_batch_into_slots(
                miss_slots,
                miss_eids,
                pinned_pool,
                stream,
                staging=self.prefetch_staging,
            )

        return len(miss_slots)


# ==============================================================================
# Runtime Telemetry & Dual-Stream Coordinator
# ==============================================================================

@dataclass
class RuntimeTelemetry:
    """Tracks cache hits/misses, DriftGuard triggers, and CUDA Event PCIe overlap timings."""

    record_cuda_timings: bool = True

    total_expert_lookups: int = 0
    total_expert_hits: int = 0
    decode_expert_lookups: int = 0
    decode_expert_hits: int = 0
    prefill_expert_lookups: int = 0
    prefill_expert_hits: int = 0

    scout_invocations: int = 0
    mid_checks: int = 0
    mid_triggers: int = 0
    drift_checks: int = 0
    drift_triggers: int = 0
    prefetched_experts_copied: int = 0
    mid_patch_copies: int = 0
    demand_miss_copies: int = 0
    drift_patch_copies: int = 0
    per_layer_decode_hits: dict[int, int] = field(default_factory=lambda: {l: 0 for l in OFFLOADED_LAYERS})
    per_layer_decode_lookups: dict[int, int] = field(default_factory=lambda: {l: 0 for l in OFFLOADED_LAYERS})

    # CUDA event pairs collected lazily during generation and resolved on sync
    dma_windows: list[tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list)
    wait_windows: list[tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list)
    miss_dma_windows: list[tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list)
    scout_windows: list[tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list)
    mid_windows: list[tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list)
    drift_windows: list[tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list)
    _event_pool: list[torch.cuda.Event] = field(default_factory=list)

    total_dma_ms: float = 0.0
    total_exposed_wait_ms: float = 0.0
    total_exposed_miss_dma_ms: float = 0.0
    total_scout_ms: float = 0.0
    total_mid_ms: float = 0.0
    total_drift_ms: float = 0.0

    def alloc_event_pair(self) -> tuple[torch.cuda.Event, torch.cuda.Event]:
        s = self._event_pool.pop() if self._event_pool else torch.cuda.Event(enable_timing=True)
        e = self._event_pool.pop() if self._event_pool else torch.cuda.Event(enable_timing=True)
        return s, e

    def finalize_cuda_timings(self) -> None:
        torch.cuda.synchronize()
        for s_evt, e_evt in self.dma_windows:
            self.total_dma_ms += s_evt.elapsed_time(e_evt)
            self._event_pool.extend((s_evt, e_evt))
        for s_evt, e_evt in self.wait_windows:
            self.total_exposed_wait_ms += s_evt.elapsed_time(e_evt)
            self._event_pool.extend((s_evt, e_evt))
        for s_evt, e_evt in self.miss_dma_windows:
            self.total_exposed_miss_dma_ms += s_evt.elapsed_time(e_evt)
            self._event_pool.extend((s_evt, e_evt))
        for s_evt, e_evt in self.scout_windows:
            self.total_scout_ms += s_evt.elapsed_time(e_evt)
            self._event_pool.extend((s_evt, e_evt))
        for s_evt, e_evt in self.mid_windows:
            self.total_mid_ms += s_evt.elapsed_time(e_evt)
            self._event_pool.extend((s_evt, e_evt))
        for s_evt, e_evt in self.drift_windows:
            self.total_drift_ms += s_evt.elapsed_time(e_evt)
            self._event_pool.extend((s_evt, e_evt))
        self.dma_windows.clear()
        self.wait_windows.clear()
        self.miss_dma_windows.clear()
        self.scout_windows.clear()
        self.mid_windows.clear()
        self.drift_windows.clear()


class PreGateCoordinator:
    """
    Coordinates the 3-Stage Lookahead Cascade (ScoutNet @ L1 -> MidGuard @ L6 -> DriftGuard @ L11),
    dedicated CUDA prefetch_stream DMA, and per-layer CUDA Event synchronization.
    """

    def __init__(
        self,
        scout_net: ScoutNet,
        drift_guard: DriftGuard,
        drift_threshold: float,
        vram_cache: VRAMExpertCache,
        pinned_pool: PinnedExpertPool,
        device: torch.device,
        cache_slots: int = CACHE_SLOTS_PER_LAYER,
        enable_scout: bool = True,
        enable_drift_guard: bool = True,
        stateless_naive: bool = False,
        mid_guard: DriftGuard | None = None,
        mid_threshold: float = 0.45,
        mid_fuse_weight: float = 0.75,
        drift_fuse_weight: float = 0.80,
        scout_input_layer: int = SCOUT_INPUT_LAYER,
        mid_guard_layer: int = MID_GUARD_LAYER,
        mid_target_layers: list[int] | None = None,
        drift_guard_layer: int = DRIFT_GUARD_LAYER,
        drift_target_layers: list[int] | None = None,
        target_layers: list[int] | None = None,
    ) -> None:
        self.scout_net = scout_net.eval()
        self.mid_guard = mid_guard.eval() if mid_guard is not None else None
        self.drift_guard = drift_guard.eval()
        self.mid_threshold = float(mid_threshold)
        self.mid_fuse_weight = float(mid_fuse_weight)
        self.drift_threshold = float(drift_threshold)
        self.drift_fuse_weight = float(drift_fuse_weight)

        self.scout_input_layer = int(scout_input_layer)
        self.mid_guard_layer = int(mid_guard_layer)
        self.drift_guard_layer = int(drift_guard_layer)
        self.target_layers = list(target_layers) if target_layers is not None else list(OFFLOADED_LAYERS)
        self.mid_target_layers = list(mid_target_layers) if mid_target_layers is not None else list(MID_TARGET_LAYERS)
        self.drift_target_layers = list(drift_target_layers) if drift_target_layers is not None else list(DRIFT_TARGET_LAYERS)
        self.mid_target_set = set(self.mid_target_layers)
        self.drift_target_set = set(self.drift_target_layers)
        self.mid_offset = self.target_layers.index(self.mid_target_layers[0]) if self.mid_guard is not None else 0
        self.drift_offset = self.target_layers.index(self.drift_target_layers[0])

        self.vram_cache = vram_cache
        self.pinned_pool = pinned_pool
        self.device = device
        self.cache_slots = cache_slots
        self.enable_scout = enable_scout
        self.enable_drift_guard = enable_drift_guard
        self.stateless_naive = stateless_naive

        # Dedicated hardware DMA stream running concurrently with default compute stream
        self.prefetch_stream = torch.cuda.Stream(device=device)
        self.layer_events: dict[int, torch.cuda.Event] = {
            layer_idx: torch.cuda.Event(enable_timing=False) for layer_idx in self.target_layers
        }
        self.h_scout_ready_event = torch.cuda.Event(enable_timing=False)
        self.h_mid_ready_event = torch.cuda.Event(enable_timing=False)
        self.h11_ready_event = torch.cuda.Event(enable_timing=False)

        # Transient per-forward-pass state linking Scout -> MidGuard -> DriftGuard
        self.current_h_scout: torch.Tensor | None = None
        self.current_stage_logits: torch.Tensor | None = None
        self.pending_candidates: dict[int, list[int]] = {}
        self.enqueued_layers: set[int] = set()
        self.mid_patched_layers: set[int] = set()
        self.drift_patched_layers: set[int] = set()
        self.prefetch_horizon: int = PREFETCH_HORIZON
        self.prefetch_max_k: int = PREFETCH_MAX_K
        self.prefetch_prob_thresh: float = PREFETCH_PROB_THRESH
        self.telemetry = RuntimeTelemetry()

    def _enqueue_layer_prefetch(self, layer_idx: int) -> None:
        if layer_idx in self.enqueued_layers:
            return
        chosen = self.pending_candidates.get(layer_idx, [])
        self.enqueued_layers.add(layer_idx)
        rec = self.telemetry.record_cuda_timings
        if chosen:
            if rec:
                dma_start, dma_end = self.telemetry.alloc_event_pair()
                dma_start.record(self.prefetch_stream)
            copied = self.vram_cache.prefetch_layer(
                layer_idx, chosen, self.pinned_pool, self.prefetch_stream, speculative=True
            )
            if layer_idx in self.drift_patched_layers:
                self.telemetry.drift_patch_copies += copied
            elif layer_idx in self.mid_patched_layers:
                self.telemetry.mid_patch_copies += copied
            else:
                self.telemetry.prefetched_experts_copied += copied
            self.layer_events[layer_idx].record(self.prefetch_stream)
            if rec:
                dma_end.record(self.prefetch_stream)
                self.telemetry.dma_windows.append((dma_start, dma_end))
        else:
            self.layer_events[layer_idx].record(self.prefetch_stream)

    def schedule_prefetch_after_layer(self, current_layer: int) -> None:
        """
        Sliding-horizon DMA pacing: called right after Layer L queues compute so urgent
        misses ALWAYS enter the Copy Engine ahead of future Layer L+horizon prefetches.
        """
        if not self.enable_scout or not self.pending_candidates:
            return
        next_layer = current_layer + self.prefetch_horizon
        if next_layer not in self.vram_cache.caches:
            return
        if self.enable_drift_guard:
            # Hold L8..L15 until Layer 6 MidGuard executes, and L13..L15 until Layer 11 DriftGuard executes
            if self.mid_guard is not None and next_layer in self.mid_target_set and current_layer <= self.mid_guard_layer:
                return
            if next_layer in self.drift_target_set and current_layer <= self.drift_guard_layer:
                return
        self._enqueue_layer_prefetch(next_layer)

    def on_scout_output(self, hidden_states: torch.Tensor) -> None:
        """Hook on Scout input layer (Layer 1): run ScoutNet on decode tokens and pace L+horizon."""
        if not self.enable_scout:
            return
        h_s = hidden_states.detach().reshape(-1, hidden_states.shape[-1])
        self.pending_candidates.clear()
        self.enqueued_layers.clear()
        self.mid_patched_layers.clear()
        self.drift_patched_layers.clear()

        # Skip speculative prefetching during prompt prefill (T > 1) to avoid cache thrash & TTFT bloat
        if h_s.shape[0] > 1:
            self.current_h_scout = None
            self.current_stage_logits = None
            return

        compute_stream = torch.cuda.current_stream(self.device)
        self.current_h_scout = h_s

        rec = self.telemetry.record_cuda_timings
        if rec:
            s_evt, e_evt = self.telemetry.alloc_event_pair()
            s_evt.record(compute_stream)

        with torch.inference_mode():
            scout_logits = self.scout_net(h_s.float())  # [1, num_target_layers, 64]
            self.current_stage_logits = scout_logits.clone()
            probs = torch.sigmoid(scout_logits[0])
            max_k = min(max(2, (self.cache_slots * 3) // 4), self.prefetch_max_k)
            top_vals, top_idx = torch.topk(probs, k=max_k, dim=-1)
            masked_idx = torch.where(top_vals >= self.prefetch_prob_thresh, top_idx, -1).to(torch.int32)

        if rec:
            e_evt.record(compute_stream)
            self.telemetry.scout_windows.append((s_evt, e_evt))
        self.telemetry.scout_invocations += 1

        idx_cpu = masked_idx.cpu().tolist()
        for offset, layer_idx in enumerate(self.target_layers):
            self.pending_candidates[layer_idx] = [eid for eid in idx_cpu[offset] if eid >= 0]

        self.h_scout_ready_event.record(compute_stream)
        self.prefetch_stream.wait_event(self.h_scout_ready_event)

        # Queue ONLY immediate horizon layers (e.g., L2 & L3) so single Copy Engine stays clear for demand misses
        for layer_idx in self.target_layers[: self.prefetch_horizon]:
            self._enqueue_layer_prefetch(layer_idx)

    def on_layer3_output(self, hidden_states: torch.Tensor) -> None:
        """Backward-compatible alias delegating to on_scout_output."""
        self.on_scout_output(hidden_states)

    def on_mid_guard_output(self, hidden_states: torch.Tensor) -> None:
        """
        Hook on Layer 6 output (AI #2.5 MidGuard):
        Checks cos_sim(h_1, h_6), refines Layers 8..15 manifests before DMA enters Copy Engine,
        and immediately enqueues Layer 8.
        """
        if self.mid_guard is None or self.current_h_scout is None or self.current_stage_logits is None:
            return
        h_mid = hidden_states.detach().reshape(-1, hidden_states.shape[-1])
        if h_mid.shape[0] > 1 or not self.enable_drift_guard:
            return

        compute_stream = torch.cuda.current_stream(self.device)
        first_mid_layer = self.mid_target_layers[0]
        self.telemetry.mid_checks += 1
        rec = self.telemetry.record_cuda_timings

        if rec:
            m_start, m_end = self.telemetry.alloc_event_pair()
            m_start.record(compute_stream)

        with torch.inference_mode():
            cos_sim = F.cosine_similarity(self.current_h_scout.float(), h_mid.float(), dim=-1)
            min_sim = float(cos_sim.min().item())
            if min_sim >= self.mid_threshold:
                if rec:
                    m_end.record(compute_stream)
                    self.telemetry.mid_windows.append((m_start, m_end))
                self._enqueue_layer_prefetch(first_mid_layer)
                return

            self.telemetry.mid_triggers += 1
            mg_logits = self.mid_guard(h_mid.float())
            prior = self.current_stage_logits[:, self.mid_offset :, :]
            fused_logits = self.mid_fuse_weight * mg_logits + (1.0 - self.mid_fuse_weight) * prior
            self.current_stage_logits[:, self.mid_offset :, :] = fused_logits
            probs = torch.sigmoid(fused_logits[0])
            max_k = min(max(2, (self.cache_slots * 3) // 4), self.prefetch_max_k)
            top_vals, top_idx = torch.topk(probs, k=max_k, dim=-1)
            masked_idx = torch.where(top_vals >= self.prefetch_prob_thresh, top_idx, -1).to(torch.int32)

        if rec:
            m_end.record(compute_stream)
            self.telemetry.mid_windows.append((m_start, m_end))

        idx_cpu = masked_idx.cpu().tolist()
        for offset, layer_idx in enumerate(self.mid_target_layers):
            self.pending_candidates[layer_idx] = [eid for eid in idx_cpu[offset] if eid >= 0]
            self.mid_patched_layers.add(layer_idx)

        self.h_mid_ready_event.record(compute_stream)
        self.prefetch_stream.wait_event(self.h_mid_ready_event)
        self._enqueue_layer_prefetch(first_mid_layer)

    def on_layer11_output(self, hidden_states: torch.Tensor) -> None:
        """
        Hook on Layer 11 output (AI #3 DriftGuard):
        Measures cosine drift cos_sim(h_scout, h_11), refines Layers 13..15 manifests
        before they enter prefetch_stream, and immediately enqueues Layer 13.
        """
        if self.current_h_scout is None or self.current_stage_logits is None:
            return

        h11 = hidden_states.detach().reshape(-1, hidden_states.shape[-1])
        if h11.shape[0] > 1 or not self.enable_drift_guard:
            return

        compute_stream = torch.cuda.current_stream(self.device)
        first_drift_layer = self.drift_target_layers[0]
        self.telemetry.drift_checks += 1
        rec = self.telemetry.record_cuda_timings

        if rec:
            d_start, d_end = self.telemetry.alloc_event_pair()
            d_start.record(compute_stream)

        with torch.inference_mode():
            cos_sim = F.cosine_similarity(self.current_h_scout.float(), h11.float(), dim=-1)
            min_sim = float(cos_sim.min().item())
            if min_sim >= self.drift_threshold:
                if rec:
                    d_end.record(compute_stream)
                    self.telemetry.drift_windows.append((d_start, d_end))
                self._enqueue_layer_prefetch(first_drift_layer)
                return

            self.telemetry.drift_triggers += 1
            dg_logits = self.drift_guard(h11.float())
            prior = self.current_stage_logits[:, self.drift_offset :, :]
            fused_logits = self.drift_fuse_weight * dg_logits + (1.0 - self.drift_fuse_weight) * prior
            probs = torch.sigmoid(fused_logits[0])
            max_k = min(max(2, (self.cache_slots * 3) // 4), self.prefetch_max_k)
            top_vals, top_idx = torch.topk(probs, k=max_k, dim=-1)
            masked_idx = torch.where(top_vals >= self.prefetch_prob_thresh, top_idx, -1).to(torch.int32)

        if rec:
            d_end.record(compute_stream)
            self.telemetry.drift_windows.append((d_start, d_end))

        idx_cpu = masked_idx.cpu().tolist()
        for offset, layer_idx in enumerate(self.drift_target_layers):
            self.pending_candidates[layer_idx] = [eid for eid in idx_cpu[offset] if eid >= 0]
            self.drift_patched_layers.add(layer_idx)

        self.h11_ready_event.record(compute_stream)
        self.prefetch_stream.wait_event(self.h11_ready_event)
        self._enqueue_layer_prefetch(first_drift_layer)


# ==============================================================================
# Drop-in Offloaded OlmoeExperts Module
# ==============================================================================

class PreGateExpertsModule(nn.Module):
    """
    Drop-in replacement for OlmoeExperts on offloaded layers.
    Synchronizes only on its own layer_event, executes decode tokens via contiguous
    batched_mm (torch.bmm) matching Stock OLMoE kernel order, executes grouped prefill
    when active experts fit in capacity, and fetches misses synchronously from pinned DDR5.
    """

    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        act_fn: nn.Module,
        coordinator: PreGateCoordinator,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.act_fn = act_fn
        self.coordinator = coordinator

    def _run_expert(
        self,
        current_state: torch.Tensor,
        gate_up_w: torch.Tensor,
        down_w: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        gate, up = F.linear(current_state, gate_up_w).chunk(2, dim=-1)
        hidden = self.act_fn(gate) * up
        out = F.linear(hidden, down_w)
        return out * weights

    def _run_grouped_subset(
        self,
        cache: LayerSlotCache,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        subset_eids: list[int],
        accum_fp32: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run F.grouped_mm over cached slots for the specified active expert subset."""
        num_tokens, hidden_dim = hidden_states.shape
        num_top_k = top_k_index.shape[-1]
        lut_list = [-1] * self.num_experts
        for eid in subset_eids:
            lut_list[eid] = cache.expert_to_slot[eid]
        lut = torch.tensor(lut_list, device=hidden_states.device, dtype=torch.long)

        flat_slots = lut[top_k_index.reshape(-1)]
        if accum_fp32 is None:
            slot_g, perm = torch.sort(flat_slots)
            x_g = hidden_states[perm // num_top_k]
            counts = torch.histc(slot_g.int(), bins=cache.capacity, min=0, max=cache.capacity - 1)
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            gu_out = F.grouped_mm(x_g, cache.gate_up_buf.transpose(-2, -1), offs=offs)
            g, u = gu_out.chunk(2, dim=-1)
            dn_out = F.grouped_mm(self.act_fn(g) * u, cache.down_buf.transpose(-2, -1), offs=offs)
            w_out = dn_out * top_k_weights.reshape(-1)[perm].unsqueeze(-1)
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(perm.size(0), device=hidden_states.device)
            return w_out[inv_perm].view(num_tokens, num_top_k, hidden_dim).sum(dim=1).to(hidden_states.dtype)

        active_pos = torch.nonzero(flat_slots >= 0, as_tuple=False).reshape(-1)
        if active_pos.numel() == 0:
            return accum_fp32
        sel_slots = flat_slots[active_pos]
        slot_g, perm = torch.sort(sel_slots)
        orig_pos = active_pos[perm]
        tok_g = orig_pos // num_top_k
        x_g = hidden_states[tok_g]
        counts = torch.histc(slot_g.int(), bins=cache.capacity, min=0, max=cache.capacity - 1)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        gu_out = F.grouped_mm(x_g, cache.gate_up_buf.transpose(-2, -1), offs=offs)
        g, u = gu_out.chunk(2, dim=-1)
        dn_out = F.grouped_mm(self.act_fn(g) * u, cache.down_buf.transpose(-2, -1), offs=offs)
        w_out = dn_out * top_k_weights.reshape(-1)[orig_pos].unsqueeze(-1)
        accum_fp32.index_add_(0, tok_g, w_out.float())
        return accum_fp32

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        compute_stream = torch.cuda.current_stream(hidden_states.device)
        vram_cache = self.coordinator.vram_cache
        cache = vram_cache.caches[self.layer_idx]
        pinned_pool = self.coordinator.pinned_pool
        tel = self.coordinator.telemetry
        rec = tel.record_cuda_timings

        # Wait only for THIS layer's async DMA event if Scout prefetch actually scheduled this layer
        if self.coordinator.enable_scout and self.layer_idx in self.coordinator.enqueued_layers:
            if rec:
                w_start, w_end = tel.alloc_event_pair()
                w_start.record(compute_stream)
            compute_stream.wait_event(self.coordinator.layer_events[self.layer_idx])
            if rec:
                w_end.record(compute_stream)
                tel.wait_windows.append((w_start, w_end))

        # Naive synchronous baseline clears hot slots every layer call -> 0% cache retention
        if self.coordinator.stateless_naive:
            cache.reset()

        num_tokens = hidden_states.shape[0]
        num_top_k = top_k_index.shape[-1]
        hidden_dim = hidden_states.shape[-1]

        # Fast decode path (num_tokens == 1): exact batched_mm (torch.bmm) over slot buffers
        if num_tokens == 1:
            idx_list = top_k_index[0].tolist()
            protected = set(idx_list)

            # Single-pass hit check + SLRU touch before handling any misses
            misses: list[int] = []
            for eid in idx_list:
                tel.total_expert_lookups += 1
                tel.decode_expert_lookups += 1
                tel.per_layer_decode_lookups[self.layer_idx] += 1
                if cache.contains(eid):
                    cache.get_slot(eid)
                    tel.total_expert_hits += 1
                    tel.decode_expert_hits += 1
                    tel.per_layer_decode_hits[self.layer_idx] += 1
                else:
                    misses.append(eid)
                    tel.demand_miss_copies += 1

            if misses:
                if rec:
                    m_start, m_end = tel.alloc_event_pair()
                    m_start.record(compute_stream)
                cache.ensure_experts_batch(
                    misses,
                    pinned_pool,
                    compute_stream,
                    protected=protected,
                    staging=vram_cache.compute_staging,
                )
                if rec:
                    m_end.record(compute_stream)
                    tel.miss_dma_windows.append((m_start, m_end))

            slot_ids_t = torch.tensor(
                [cache.expert_to_slot[eid] for eid in idx_list],
                device=hidden_states.device,
                dtype=torch.long,
            )
            x_rep = hidden_states.expand(num_top_k, hidden_dim)
            gu_sel = cache.gate_up_buf[slot_ids_t]
            proj_out = torch.bmm(gu_sel, x_rep.unsqueeze(-1)).squeeze(-1)
            gate, up = proj_out.chunk(2, dim=-1)
            mid = self.act_fn(gate) * up
            dn_sel = cache.down_buf[slot_ids_t]
            out = torch.bmm(dn_sel, mid.unsqueeze(-1)).squeeze(-1)
            weighted = out * top_k_weights.reshape(-1, 1)
            out_final = weighted.view(1, num_top_k, hidden_dim).sum(dim=1).to(hidden_states.dtype)
            # Queue L+horizon speculative prefetch AFTER L's urgent misses & compute
            self.coordinator.schedule_prefetch_after_layer(self.layer_idx)
            return out_final

        # Prefill path (num_tokens > 1): chunked grouped_mm preserving SLRU hot spine
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit_list = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().reshape(-1).tolist()

        expert_hit_list = [eid for eid in expert_hit_list if eid != self.num_experts]
        hit_eids = [eid for eid in expert_hit_list if cache.contains(eid)]
        miss_eids = [eid for eid in expert_hit_list if not cache.contains(eid)]

        tel.total_expert_lookups += len(expert_hit_list)
        tel.prefill_expert_lookups += len(expert_hit_list)
        tel.total_expert_hits += len(hit_eids)
        tel.prefill_expert_hits += len(hit_eids)
        tel.demand_miss_copies += len(miss_eids)

        if len(expert_hit_list) <= cache.capacity:
            protected = set(expert_hit_list)
            for eid in hit_eids:
                cache.get_slot(eid, promote=False)
            if miss_eids:
                if rec:
                    m_start, m_end = tel.alloc_event_pair()
                    m_start.record(compute_stream)
                cache.ensure_experts_batch(
                    miss_eids,
                    pinned_pool,
                    compute_stream,
                    protected=protected,
                    staging=vram_cache.compute_staging,
                )
                if rec:
                    m_end.record(compute_stream)
                    tel.miss_dma_windows.append((m_start, m_end))
            return self._run_grouped_subset(
                cache, hidden_states, top_k_index, top_k_weights, expert_hit_list, accum_fp32=None
            )

        # Multi-chunk prefill: execute cached hits first, then stream miss chunks in probation slots
        accum_fp32 = torch.zeros_like(hidden_states, dtype=torch.float32)
        if hit_eids:
            self._run_grouped_subset(
                cache, hidden_states, top_k_index, top_k_weights, hit_eids, accum_fp32=accum_fp32
            )

        spine_keep = set(cache.protected_lru.keys())
        chunk_cap = max(1, cache.capacity - len(spine_keep))
        for start in range(0, len(miss_eids), chunk_cap):
            chunk = miss_eids[start : start + chunk_cap]
            chunk_prot = spine_keep | set(chunk)
            if rec:
                m_start, m_end = tel.alloc_event_pair()
                m_start.record(compute_stream)
            cache.ensure_experts_batch(
                chunk,
                pinned_pool,
                compute_stream,
                protected=chunk_prot,
                staging=vram_cache.compute_staging,
                protect_hot_spine=True,
            )
            if rec:
                m_end.record(compute_stream)
                tel.miss_dma_windows.append((m_start, m_end))
            self._run_grouped_subset(
                cache, hidden_states, top_k_index, top_k_weights, chunk, accum_fp32=accum_fp32
            )

        return accum_fp32.to(hidden_states.dtype)


# ==============================================================================
# Baseline Reference & DriftGuard Calibration
# ==============================================================================

def build_or_load_baseline_and_drift_guard(
    tokenizer: AutoTokenizer,
    force_recalibrate: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Phase 0: When cached files do not exist yet, run unmodified OLMoE once to:
      1) Record baseline peak VRAM and exact greedy tokens on the 5 test prompts.
      2) Harvest real (h_3, h_11, Y_13_15) traces and train DriftGuard (~2s on RTX 5080).
    Then completely unload the baseline model so Phase 1 starts with clean 0 MB VRAM.
    """
    if (
        not force_recalibrate
        and os.path.exists(DRIFT_CKPT_PATH)
        and os.path.exists(BASELINE_REF_PATH)
    ):
        baseline_refs = torch.load(BASELINE_REF_PATH, map_location="cpu", weights_only=True)
        drift_ckpt = torch.load(DRIFT_CKPT_PATH, map_location="cpu", weights_only=True)
        return baseline_refs, drift_ckpt

    print("=" * 72)
    print("PHASE 0: UNMODIFIED BASELINE REFERENCE & DRIFTGUARD CALIBRATION")
    print("=" * 72)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    base_model = load_pretrained_fast(
        AutoModelForCausalLM,
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    base_model.eval()
    print(f"Loaded unmodified OLMoE baseline in {time.perf_counter() - t0:.2f}s.")

    # 1. Generate baseline greedy tokens on 5 test prompts
    embed_dev = base_model.model.embed_tokens.weight.device
    baseline_outputs: list[dict[str, Any]] = []
    t_gen0 = time.perf_counter()
    with torch.inference_mode():
        for prompt in TEST_PROMPTS:
            enc = tokenizer(prompt, return_tensors="pt")
            input_ids = enc["input_ids"].to(embed_dev)
            attn_mask = enc["attention_mask"].to(embed_dev)
            gen = base_model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            new_tokens = gen[0, input_ids.shape[1] :].cpu()
            baseline_outputs.append({
                "prompt": prompt,
                "new_tokens": new_tokens,
                "text": tokenizer.decode(new_tokens, skip_special_tokens=True),
            })
    base_gen_time = time.perf_counter() - t_gen0
    base_peak_alloc_bytes = int(torch.cuda.max_memory_allocated())
    base_peak_res_bytes = int(torch.cuda.max_memory_reserved())
    print(
        f"Baseline 5-prompt generation ({base_gen_time:.2f}s) | "
        f"Peak VRAM alloc: {base_peak_alloc_bytes/(1024**2):.2f} MB | "
        f"Peak VRAM reserved: {base_peak_res_bytes/(1024**2):.2f} MB"
    )

    baseline_refs = {
        "peak_allocated_bytes": base_peak_alloc_bytes,
        "peak_reserved_bytes": base_peak_res_bytes,
        "gen_elapsed_sec": base_gen_time,
        "outputs": baseline_outputs,
    }
    torch.save(baseline_refs, BASELINE_REF_PATH)

    if os.path.exists(DRIFT_CKPT_PATH) and not force_recalibrate:
        del base_model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        return baseline_refs, torch.load(DRIFT_CKPT_PATH, map_location="cpu", weights_only=True)

    # 2. Fallback: harvest real Layer 1 + Layer 11 states + Layer 13..15 router targets for DriftGuard
    from datasets import load_dataset

    harvest_texts = list(TEST_PROMPTS)
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        buf: list[str] = []
        for row in ds:
            line = row["text"].strip()
            if not line or (line.startswith("=") and line.endswith("=")):
                continue
            buf.append(line)
            if len(" ".join(buf).split()) >= 180:
                harvest_texts.append(" ".join(buf))
                buf = []
                if len(harvest_texts) >= 45:
                    break
    except Exception:
        pass

    cap: dict[str, Any] = {"h1": None, "h11": None, "gates": {}}
    handles = []

    def cap_h1(_mod, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        cap["h1"] = t.detach().reshape(-1, t.shape[-1]).cpu()

    def cap_h11(_mod, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        cap["h11"] = t.detach().reshape(-1, t.shape[-1]).cpu()

    def cap_gate(l_idx: int):
        def _hook(_mod, _inp, out):
            idx = out[2].detach().cpu() if (isinstance(out, tuple) and len(out) >= 3) else out.detach().cpu()
            cap["gates"][l_idx] = idx.reshape(-1, TOP_K_ACTIVE)
        return _hook

    handles.append(base_model.model.layers[SCOUT_INPUT_LAYER].register_forward_hook(cap_h1))
    handles.append(base_model.model.layers[DRIFT_GUARD_LAYER].register_forward_hook(cap_h11))
    for l_idx in DRIFT_TARGET_LAYERS:
        handles.append(base_model.model.layers[l_idx].mlp.gate.register_forward_hook(cap_gate(l_idx)))

    h1_list, h11_list, y_list = [], [], []
    with torch.inference_mode():
        for txt in harvest_texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=256)
            seq_len = int(enc["input_ids"].shape[1])
            cap["h1"] = None
            cap["h11"] = None
            cap["gates"].clear()
            _ = base_model(input_ids=enc["input_ids"].to(embed_dev), use_cache=False)

            y_seq = torch.zeros((seq_len, len(DRIFT_TARGET_LAYERS), NUM_EXPERTS), dtype=torch.float32)
            for out_i, l_idx in enumerate(DRIFT_TARGET_LAYERS):
                y_seq[:, out_i, :].scatter_(-1, cap["gates"][l_idx].long(), 1.0)
            h1_list.append(cap["h1"].to(torch.float16))
            h11_list.append(cap["h11"].to(torch.float16))
            y_list.append(y_seq)

    for h in handles:
        h.remove()

    # Unload baseline model completely before training DriftGuard & loading PreGate
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    H1 = torch.cat(h1_list, dim=0)
    H11 = torch.cat(h11_list, dim=0)
    Y13_15 = torch.cat(y_list, dim=0)

    cos_all = F.cosine_similarity(H1.float(), H11.float(), dim=-1)
    drift_threshold = float(torch.quantile(cos_all, 0.70).item())
    print(
        f"Harvested {H11.shape[0]} tokens for DriftGuard | "
        f"cos_sim(h_1, h_11): mean={cos_all.mean():.4f}, p25={torch.quantile(cos_all, 0.25):.4f}, "
        f"p70={drift_threshold:.4f}"
    )

    # Train DriftGuard fallback on RTX 5080
    device = torch.device("cuda")
    n_tot = H11.shape[0]
    n_train = int(0.85 * n_tot)
    X_tr = H11[:n_train].to(device=device, dtype=torch.float32)
    Y_tr = Y13_15[:n_train].to(device=device, dtype=torch.float32)
    X_va = H11[n_train:].to(device=device, dtype=torch.float32)
    Y_va = Y13_15[n_train:].to(device=device, dtype=torch.float32)

    scout_ckpt = torch.load(SCOUT_CKPT_PATH, map_location="cpu", weights_only=True)
    scout_net = build_predictor_from_config(scout_ckpt["config"], default_layers=len(OFFLOADED_LAYERS), default_hidden=640).to(device)
    scout_net.load_state_dict(scout_ckpt["model_state_dict"])
    scout_net.eval()
    drift_off = len(OFFLOADED_LAYERS) - len(DRIFT_TARGET_LAYERS)
    with torch.inference_mode():
        scout_va_13_15 = scout_net(H1[n_train:].to(device=device, dtype=torch.float32))[:, drift_off:, :]
        scout_r12 = (torch.gather(Y_va, -1, torch.topk(scout_va_13_15, 12, -1).indices).sum(-1) / 8.0).mean().item()
        scout_r16 = (torch.gather(Y_va, -1, torch.topk(scout_va_13_15, 16, -1).indices).sum(-1) / 8.0).mean().item()

    torch.manual_seed(42)
    dg = DriftGuard().to(device)
    opt = torch.optim.AdamW(dg.parameters(), lr=1e-3, weight_decay=1e-2)
    crit = nn.BCEWithLogitsLoss()
    t_dg = time.perf_counter()
    for _ in range(30):
        dg.train()
        perm = torch.randperm(n_train, device=device)
        for s in range(0, n_train, 256):
            idx = perm[s : s + 256]
            opt.zero_grad(set_to_none=True)
            loss = crit(dg(X_tr[idx]), Y_tr[idx])
            loss.backward()
            opt.step()

    dg.eval()
    with torch.inference_mode():
        dg_logits = dg(X_va)
        fused_logits = 0.80 * dg_logits + 0.20 * scout_va_13_15
        dg_r12 = (torch.gather(Y_va, -1, torch.topk(dg_logits, 12, -1).indices).sum(-1) / 8.0).mean().item()
        dg_r16 = (torch.gather(Y_va, -1, torch.topk(dg_logits, 16, -1).indices).sum(-1) / 8.0).mean().item()
        fused_r12 = (torch.gather(Y_va, -1, torch.topk(fused_logits, 12, -1).indices).sum(-1) / 8.0).mean().item()
        fused_r16 = (torch.gather(Y_va, -1, torch.topk(fused_logits, 16, -1).indices).sum(-1) / 8.0).mean().item()

    print(
        f"Trained DriftGuard ({sum(p.numel() for p in dg.parameters()):,} params) in {time.perf_counter() - t_dg:.2f}s | "
        f"L13-15 Recall@12: Scout={scout_r12*100:.2f}% -> DriftGuard={dg_r12*100:.2f}% (Fused={fused_r12*100:.2f}%) | "
        f"Recall@16: Scout={scout_r16*100:.2f}% -> DriftGuard={dg_r16*100:.2f}% (Fused={fused_r16*100:.2f}%)"
    )

    drift_ckpt = {
        "model_state_dict": {k: v.detach().cpu() for k, v in dg.state_dict().items()},
        "config": {
            "input_dim": 2048,
            "hidden_dim": 384,
            "num_layers": len(DRIFT_TARGET_LAYERS),
            "num_experts": NUM_EXPERTS,
            "dropout": 0.20,
            "skip_scale": 0.5,
            "arch": "wide_skip",
        },
        "drift_guard_layer": DRIFT_GUARD_LAYER,
        "drift_target_layers": list(DRIFT_TARGET_LAYERS),
        "drift_threshold": drift_threshold,
        "fuse_weight": 0.80,
        "metrics": {
            "scout_l13_15_r12": scout_r12,
            "drift_l13_15_r12": dg_r12,
            "scout_l13_15_r16": scout_r16,
            "drift_l13_15_r16": dg_r16,
        },
    }
    torch.save(drift_ckpt, DRIFT_CKPT_PATH)

    del scout_net, dg, X_tr, Y_tr, X_va, Y_va, H1, H11, Y13_15
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    return baseline_refs, drift_ckpt


# ==============================================================================
# Build PreGate Runtime Engine (VRAM < 6.5 GB)
# ==============================================================================

def build_pregate_engine(
    drift_ckpt: dict[str, Any],
    device: torch.device,
    cache_slots: int = CACHE_SLOTS_PER_LAYER,
    enable_scout: bool = True,
    enable_drift_guard: bool = True,
    stateless_naive: bool = False,
    static_seed_experts: dict[int, list[int]] | None = None,
    transport: str = TRANSPORT_DEFAULT,
    use_pack_cache: bool = True,
) -> tuple[AutoModelForCausalLM, PreGateCoordinator, PinnedExpertPool, VRAMExpertCache, list[Any]]:
    """
    Zero-copy streaming loader for PreGate with pre-packed cold-cache acceleration:
      - Instantiates OLMoE skeleton on meta device (0 RAM / 0 VRAM)
      - Allocates VRAMExpertCache (K slots/layer) and PinnedExpertPool directly
      - On subsequent runs, streams pregate_resident.safetensors directly to GPU and
        pregate_offload_{transport}.bin straight into pinned DDR5 RAM (~2-4s cold start).
    """
    print("\n" + "=" * 72)
    print(f"PHASE 1: LOADING PREGATE RUNTIME (K={cache_slots}, transport={transport}, scout={enable_scout}, drift={enable_drift_guard}, naive={stateless_naive})")
    print("=" * 72)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    config = load_pretrained_fast(AutoConfig, MODEL_ID)
    # Match transformers' default experts implementation when not replaced
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    model.eval()

    hidden_dim = config.hidden_size
    inter_dim = config.intermediate_size

    # 1. Load ScoutNet (AI #2) + MidGuard (AI #2.5) + DriftGuard (AI #3) onto GPU
    scout_ckpt = torch.load(SCOUT_CKPT_PATH, map_location="cpu", weights_only=True)
    sc_cfg = scout_ckpt["config"]
    target_layers = list(sc_cfg.get("target_layers", OFFLOADED_LAYERS))
    resident_layers = [l for l in range(config.num_hidden_layers) if l not in target_layers]
    scout_input_layer = int(sc_cfg.get("scout_input_layer", SCOUT_INPUT_LAYER))

    vram_cache = VRAMExpertCache(
        layers=target_layers,
        capacity=cache_slots,
        hidden_dim=hidden_dim,
        intermediate_dim=inter_dim,
        device=device,
        transport=transport,
    )

    scout_net = build_predictor_from_config(sc_cfg, default_layers=len(target_layers), default_hidden=640).to(device)
    scout_net.load_state_dict(scout_ckpt["model_state_dict"])
    scout_net.eval()

    mid_guard: DriftGuard | None = None
    mid_layer = int(drift_ckpt.get("mid_guard_layer", MID_GUARD_LAYER))
    mid_targets = list(drift_ckpt.get("mid_target_layers", MID_TARGET_LAYERS))
    mid_thresh = float(drift_ckpt.get("mid_threshold", 0.45))
    mid_fuse_w = 0.75
    if "mid_guard" in drift_ckpt:
        mg_payload = drift_ckpt["mid_guard"]
        mid_guard = build_predictor_from_config(mg_payload["config"], default_layers=len(mid_targets), default_hidden=384).to(device)
        mid_guard.load_state_dict(mg_payload["model_state_dict"])
        mid_guard.eval()
        mid_fuse_w = float(mg_payload.get("fuse_weight", 0.75))

    drift_layer = int(drift_ckpt.get("drift_guard_layer", DRIFT_GUARD_LAYER))
    drift_targets = list(drift_ckpt.get("drift_target_layers", DRIFT_TARGET_LAYERS))
    dg_cfg = drift_ckpt.get("config", {"input_dim": hidden_dim, "hidden_dim": 256, "num_layers": len(drift_targets), "arch": "mlp"})
    drift_guard = build_predictor_from_config(dg_cfg, default_layers=len(drift_targets), default_hidden=256).to(device)
    drift_guard.load_state_dict(drift_ckpt["model_state_dict"])
    drift_guard.eval()
    drift_fuse_w = float(drift_ckpt.get("fuse_weight", 0.80))

    pinned_pool = PinnedExpertPool(transport=transport, hidden_dim=hidden_dim, inter_dim=inter_dim)
    coordinator = PreGateCoordinator(
        scout_net=scout_net,
        drift_guard=drift_guard,
        drift_threshold=float(drift_ckpt["drift_threshold"]),
        vram_cache=vram_cache,
        pinned_pool=pinned_pool,
        device=device,
        cache_slots=cache_slots,
        enable_scout=enable_scout,
        enable_drift_guard=enable_drift_guard,
        stateless_naive=stateless_naive,
        mid_guard=mid_guard,
        mid_threshold=mid_thresh,
        mid_fuse_weight=mid_fuse_w,
        drift_fuse_weight=drift_fuse_w,
        scout_input_layer=scout_input_layer,
        mid_guard_layer=mid_layer,
        mid_target_layers=mid_targets,
        drift_guard_layer=drift_layer,
        drift_target_layers=drift_targets,
        target_layers=target_layers,
    )

    # 3. Check if valid pre-packed cold cache exists (skips 7-shard safetensors slicing/quantization)
    pack_res_path = os.path.join(CHECKPOINTS_DIR, "pregate_resident.safetensors")
    pack_bin_path = os.path.join(CHECKPOINTS_DIR, f"pregate_offload_{transport}.bin")
    pack_meta_path = os.path.join(CHECKPOINTS_DIR, f"pregate_pack_{transport}.json")
    pack_valid = False
    if use_pack_cache and os.path.exists(pack_res_path) and os.path.exists(pack_bin_path) and os.path.exists(pack_meta_path):
        try:
            with open(pack_meta_path, "r", encoding="utf-8") as mf:
                pm = json.load(mf)
            pack_valid = (
                pm.get("version") == 1
                and pm.get("model_id") == MODEL_ID
                and pm.get("transport") == transport
                and pm.get("resident_layers") == resident_layers
                and pm.get("target_layers") == target_layers
                and pm.get("hidden_dim") == hidden_dim
                and pm.get("inter_dim") == inter_dim
                and os.path.getsize(pack_bin_path) == pm.get("total_offload_bytes")
            )
        except Exception:
            pack_valid = False

    # Allocate pinned DDR5 host buffers for offloaded layers; pre-allocate resident GPU buffers only on HF build
    if not pack_valid:
        for layer_idx in resident_layers:
            exp_mod = model.model.layers[layer_idx].mlp.experts
            exp_mod.gate_up_proj = nn.Parameter(
                torch.empty((NUM_EXPERTS, 2 * inter_dim, hidden_dim), device=device, dtype=torch.bfloat16),
                requires_grad=False,
            )
            exp_mod.down_proj = nn.Parameter(
                torch.empty((NUM_EXPERTS, hidden_dim, inter_dim), device=device, dtype=torch.bfloat16),
                requires_grad=False,
            )

    pinned_layers = 0
    pageable_fallback_layers: list[int] = []
    alloc_shape = (NUM_EXPERTS, pinned_pool.expert_packed_bytes) if transport == "int8" else (NUM_EXPERTS, 3 * inter_dim, hidden_dim)
    alloc_dtype = torch.uint8 if transport == "int8" else torch.bfloat16
    for layer_idx in target_layers:
        layer = model.model.layers[layer_idx]
        act_fn = layer.mlp.experts.act_fn
        try:
            packed_pinned = torch.empty(
                alloc_shape,
                dtype=alloc_dtype,
                pin_memory=True,
            )
            pinned_layers += 1
        except RuntimeError:
            # Windows WDDM pinned-memory limit can tighten when browsers/IDEs hold RAM;
            # fall back cleanly to pageable DDR5 for remaining layers rather than failing OOM.
            packed_pinned = torch.empty(
                alloc_shape,
                dtype=alloc_dtype,
                pin_memory=False,
            )
            pageable_fallback_layers.append(layer_idx)
        pinned_pool.register_packed_layer(layer_idx, packed_pinned)
        layer.mlp.experts = PreGateExpertsModule(
            layer_idx=layer_idx,
            num_experts=NUM_EXPERTS,
            act_fn=act_fn,
            coordinator=coordinator,
        ).to(device)
    if pageable_fallback_layers:
        print(
            f"[Note] WDDM pinned pool quota reached; {pinned_layers} layers pinned in DDR5, "
            f"layers {pageable_fallback_layers} using pageable DDR5 fallback."
        )

    # Materialize rotary_emb buffer directly on GPU (not stored in safetensors)
    model.model.rotary_emb = OlmoeRotaryEmbedding(config=config).to(device)

    def _assign_module_param(full_name: str, tensor_gpu: torch.Tensor) -> None:
        parts = full_name.split(".")
        mod: Any = model
        for p in parts[:-1]:
            mod = mod[int(p)] if p.isdigit() else getattr(mod, p)
        setattr(mod, parts[-1], nn.Parameter(tensor_gpu, requires_grad=False))

    # 4. Fast pre-packed cold loader OR zero-copy safetensors builder
    load_mode = "prepacked" if pack_valid else "safetensors"
    if pack_valid:
        # Use device="cpu" mmap + .to(device) so safetensors never calls cuMemHostAlloc on top of pinned DDR5
        with safe_open(pack_res_path, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                _assign_module_param(key, sf.get_tensor(key).to(device=device))
        with open(pack_bin_path, "rb", buffering=0) as bf:
            for layer_idx in target_layers:
                buf_u8 = pinned_pool.packed[layer_idx].view(torch.uint8).reshape(-1)
                mv = memoryview(buf_u8.numpy())
                nbytes = len(mv)
                pos = 0
                while pos < nbytes:
                    chunk = min(256 * 1024 * 1024, nbytes - pos)
                    got = bf.readinto(mv[pos : pos + chunk])
                    if not got:
                        raise EOFError(f"Unexpected EOF reading {pack_bin_path} at layer {layer_idx}")
                    pos += got
    else:
        index_path = cached_file_fast(MODEL_ID, "model.safetensors.index.json")
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]

        shard_to_keys: dict[str, list[str]] = {}
        for key, shard_name in weight_map.items():
            shard_to_keys.setdefault(shard_name, []).append(key)

        save_resident = use_pack_cache and not os.path.exists(pack_res_path)
        resident_cpu: dict[str, torch.Tensor] = {}

        for shard_name in sorted(shard_to_keys.keys()):
            shard_path = cached_file_fast(MODEL_ID, shard_name)
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                for key in shard_to_keys[shard_name]:
                    t = sf.get_tensor(key)
                    if ".mlp.experts." in key:
                        parts = key.split(".")
                        layer_idx = int(parts[2])
                        eid = int(parts[5])
                        proj_name = parts[6]

                        if layer_idx in resident_layers:
                            exp_mod = model.model.layers[layer_idx].mlp.experts
                            t_gpu = t.to(device=device, dtype=torch.bfloat16)
                            if proj_name == "gate_proj":
                                exp_mod.gate_up_proj.data[eid, :inter_dim, :].copy_(t_gpu)
                            elif proj_name == "up_proj":
                                exp_mod.gate_up_proj.data[eid, inter_dim:, :].copy_(t_gpu)
                            elif proj_name == "down_proj":
                                exp_mod.down_proj.data[eid].copy_(t_gpu)
                        else:
                            if transport == "int8":
                                pinned_pool.write_quantized_proj(layer_idx, eid, proj_name, t)
                            else:
                                dst = pinned_pool.packed[layer_idx][eid]
                                t_bf16 = t.to(dtype=torch.bfloat16)
                                if proj_name == "gate_proj":
                                    dst[:inter_dim, :].copy_(t_bf16)
                                elif proj_name == "up_proj":
                                    dst[inter_dim : 2 * inter_dim, :].copy_(t_bf16)
                                elif proj_name == "down_proj":
                                    dst[2 * inter_dim :, :].copy_(t_bf16.contiguous().view(inter_dim, hidden_dim))
                    else:
                        t_bf16 = t.to(dtype=torch.bfloat16)
                        _assign_module_param(key, t_bf16.to(device=device))
                        if save_resident:
                            resident_cpu[key] = t_bf16

        if use_pack_cache:
            try:
                if save_resident:
                    for layer_idx in resident_layers:
                        exp_mod = model.model.layers[layer_idx].mlp.experts
                        resident_cpu[f"model.layers.{layer_idx}.mlp.experts.gate_up_proj"] = exp_mod.gate_up_proj.detach().cpu()
                        resident_cpu[f"model.layers.{layer_idx}.mlp.experts.down_proj"] = exp_mod.down_proj.detach().cpu()
                    tmp_res = pack_res_path + ".tmp"
                    save_safetensors(resident_cpu, tmp_res)
                    os.replace(tmp_res, pack_res_path)
                resident_cpu.clear()

                tmp_bin = pack_bin_path + ".tmp"
                with open(tmp_bin, "wb", buffering=0) as bf:
                    for layer_idx in target_layers:
                        buf_u8 = pinned_pool.packed[layer_idx].view(torch.uint8).reshape(-1)
                        mv = memoryview(buf_u8.numpy())
                        nbytes = len(mv)
                        pos = 0
                        while pos < nbytes:
                            chunk = min(64 * 1024 * 1024, nbytes - pos)
                            written = bf.write(mv[pos : pos + chunk])
                            pos += written
                os.replace(tmp_bin, pack_bin_path)

                meta_tmp = pack_meta_path + ".tmp"
                with open(meta_tmp, "w", encoding="utf-8") as mf:
                    json.dump(
                        {
                            "version": 1,
                            "model_id": MODEL_ID,
                            "transport": transport,
                            "resident_layers": resident_layers,
                            "target_layers": target_layers,
                            "hidden_dim": hidden_dim,
                            "inter_dim": inter_dim,
                            "total_offload_bytes": pinned_pool.total_bytes,
                        },
                        mf,
                        indent=2,
                    )
                os.replace(meta_tmp, pack_meta_path)
                print(f"[PackCache] Saved fast startup pack -> {pack_bin_path}")
            except Exception as exc:
                print(f"[PackCache] Warning: could not write startup pack ({exc})")
            finally:
                resident_cpu.clear()
                gc.collect()

    # Verify zero meta tensors remain on the model
    for name, param in model.named_parameters():
        assert param.device.type == "cuda", f"Unmaterialized parameter {name} on {param.device}"
    for name, buf in model.named_buffers():
        assert buf.device.type == "cuda", f"Unmaterialized buffer {name} on {buf.device}"

    # Warm-fill cache slots with static popularity seeds (if provided) or initial experts 0..K-1
    for layer_idx in target_layers:
        seed_ids = (
            static_seed_experts[layer_idx][:cache_slots]
            if static_seed_experts is not None
            else list(range(cache_slots))
        )
        vram_cache.prefetch_layer(layer_idx, seed_ids, pinned_pool, coordinator.prefetch_stream)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Attach Scout (L1), MidGuard (L6), and DriftGuard (L11) hooks
    hook_handles = [
        model.model.layers[scout_input_layer].register_forward_hook(
            lambda _m, _i, out: coordinator.on_scout_output(out[0] if isinstance(out, tuple) else out)
        ),
        model.model.layers[drift_layer].register_forward_hook(
            lambda _m, _i, out: coordinator.on_layer11_output(out[0] if isinstance(out, tuple) else out)
        ),
    ]
    if mid_guard is not None:
        hook_handles.append(
            model.model.layers[mid_layer].register_forward_hook(
                lambda _m, _i, out: coordinator.on_mid_guard_output(out[0] if isinstance(out, tuple) else out)
            )
        )

    load_sec = time.perf_counter() - t0
    alloc_mb = torch.cuda.memory_allocated() / (1024**2)
    print(f"PreGate runtime ready in {load_sec:.2f}s (source={load_mode}, Resident={resident_layers}, Offloaded=L{target_layers[0]}..L{target_layers[-1]})")
    print(
        f"Pinned DDR5 Expert Pool : {pinned_pool.total_bytes / (1024**3):.2f} GiB "
        f"({pinned_pool.total_bytes / 1e9:.2f} GB) across {len(target_layers)}x{NUM_EXPERTS} experts"
    )
    print(
        f"VRAM Hot-Cache Buffers  : {vram_cache.total_bytes / (1024**2):.2f} MB "
        f"({cache_slots} slots/layer x {len(target_layers)} layers)"
    )
    print(f"Static VRAM allocated   : {alloc_mb:.2f} MB ({alloc_mb / 1024:.2f} GiB)")
    print(f"Cascade Thresholds      : MidGuard(L{mid_layer})<{coordinator.mid_threshold:.4f} | DriftGuard(L{drift_layer})<{coordinator.drift_threshold:.4f}")

    return model, coordinator, pinned_pool, vram_cache, hook_handles


def main() -> None:
    parser = argparse.ArgumentParser(description="PreGate Stage 3 Asynchronous MoE Runtime")
    parser.add_argument("--model", type=str, default="base", choices=["base", "instruct"], help="Model variant")
    parser.add_argument("--transport", type=str, default=TRANSPORT_DEFAULT, choices=["int8", "bf16"], help="Offloaded expert transport format")
    parser.add_argument("--no-pack", action="store_true", help="Disable pre-packed cold-start cache files")
    parser.add_argument("--recalibrate", action="store_true", help="Re-run unmodified baseline & DriftGuard training")
    parser.add_argument("--phase0-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    configure_model_variant(args.model)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")
    device = torch.device("cuda")
    tokenizer = load_pretrained_fast(AutoTokenizer, MODEL_ID)

    if args.phase0_only:
        build_or_load_baseline_and_drift_guard(tokenizer=tokenizer, force_recalibrate=True)
        return

    # Run Phase 0 in a clean subprocess if recalibration is needed so Phase 1's CUDA
    # caching allocator never inherits Phase 0's 14.75 GB memory segments.
    if args.recalibrate or not (os.path.exists(DRIFT_CKPT_PATH) and os.path.exists(BASELINE_REF_PATH)):
        subprocess.run([sys.executable, os.path.abspath(__file__), "--model", args.model, "--phase0-only"], check=True)

    baseline_refs, drift_ckpt = build_or_load_baseline_and_drift_guard(
        tokenizer=tokenizer,
        force_recalibrate=False,
    )

    # Phase 1: Build PreGate runtime
    model, coordinator, pinned_pool, vram_cache, hook_handles = build_pregate_engine(
        drift_ckpt=drift_ckpt,
        device=device,
        transport=args.transport,
        use_pack_cache=not args.no_pack,
    )

    # Warm up cuBLAS/SDPA/ScoutNet/DriftGuard CUDA kernels (2 tokens) before resetting
    # peak memory stats & telemetry counters so measurements reflect steady-state runtime.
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
    coordinator.telemetry = RuntimeTelemetry()

    print("\n" + "=" * 72)
    print(f"END-TO-END GENERATION VERIFICATION ({len(TEST_PROMPTS)} prompts, max_new_tokens={MAX_NEW_TOKENS})")
    print("=" * 72)

    pregate_outputs: list[torch.Tensor] = []
    t_run0 = time.perf_counter()
    with torch.inference_mode():
        for i, prompt in enumerate(TEST_PROMPTS):
            enc = tokenizer(prompt, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)

            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            new_tokens = gen[0, input_ids.shape[1] :].cpu()
            pregate_outputs.append(new_tokens)

            ref_tokens = baseline_refs["outputs"][i]["new_tokens"]
            exact_match = torch.equal(new_tokens, ref_tokens)
            tok_match = int((new_tokens == ref_tokens).sum().item())
            decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
            preview = decoded.replace("\n", " ")[:120]
            print(f"[Prompt {i+1}] Token match: {tok_match}/{len(ref_tokens)} (exact={exact_match}) | {preview}...")

    coordinator.telemetry.finalize_cuda_timings()
    total_gen_sec = time.perf_counter() - t_run0

    for h in hook_handles:
        h.remove()

    # ------------------------------------------------------------------
    # Report Peak VRAM Drop, Exact Equivalence, Hit Rate & PCIe Overlap
    # ------------------------------------------------------------------
    tel = coordinator.telemetry
    pregate_peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
    pregate_peak_res_mb = torch.cuda.max_memory_reserved() / (1024**2)
    base_peak_alloc_mb = baseline_refs["peak_allocated_bytes"] / (1024**2)
    base_peak_res_mb = baseline_refs["peak_reserved_bytes"] / (1024**2)

    total_new_tokens = sum(int(t.numel()) for t in pregate_outputs)
    matched_tokens = sum(
        int((pregate_outputs[i] == baseline_refs["outputs"][i]["new_tokens"]).sum().item())
        for i in range(len(TEST_PROMPTS))
    )

    overall_hit_pct = 100.0 * tel.total_expert_hits / max(1, tel.total_expert_lookups)
    decode_hit_pct = 100.0 * tel.decode_expert_hits / max(1, tel.decode_expert_lookups)
    prefill_hit_pct = 100.0 * tel.prefill_expert_hits / max(1, tel.prefill_expert_lookups)
    hidden_dma_ms = max(0.0, tel.total_dma_ms - tel.total_exposed_wait_ms)
    overlap_pct = 100.0 * hidden_dma_ms / max(1e-6, tel.total_dma_ms)

    print("\n" + "=" * 72)
    print("STAGE 3 END-TO-END PREGATE TELEMETRY SUMMARY")
    print("=" * 72)
    print(f"Baseline Peak VRAM (unmodified) : {base_peak_alloc_mb:.2f} MB alloc | {base_peak_res_mb:.2f} MB reserved ({base_peak_res_mb/1024:.2f} GiB)")
    print(f"PreGate Peak VRAM               : {pregate_peak_alloc_mb:.2f} MB alloc ({pregate_peak_alloc_mb/1024:.2f} GiB) | {pregate_peak_res_mb:.2f} MB reserved ({pregate_peak_res_mb/1024:.2f} GiB)")
    print(f"VRAM Reduction (reserved)       : {base_peak_res_mb - pregate_peak_res_mb:.2f} MB saved ({(1 - pregate_peak_res_mb/base_peak_res_mb)*100:.1f}% drop)")
    print(f"Output Fidelity vs Baseline     : {matched_tokens}/{total_new_tokens} tokens identical ({100.0*matched_tokens/total_new_tokens:.2f}%)")
    print(f"Generation Speed                : {total_new_tokens} tokens in {total_gen_sec:.2f}s ({total_new_tokens/total_gen_sec:.2f} tok/s)")
    print("-" * 72)
    print(f"Decode Cache Hit Rate           : {decode_hit_pct:.2f}% ({tel.decode_expert_hits}/{tel.decode_expert_lookups} expert lookups)")
    print(f"Prefill Cache Hit Rate          : {prefill_hit_pct:.2f}% ({tel.prefill_expert_hits}/{tel.prefill_expert_lookups} expert lookups)")
    print(f"Overall Cache Hit Rate          : {overall_hit_pct:.2f}% ({tel.total_expert_hits}/{tel.total_expert_lookups} expert lookups)")
    print(f"ScoutNet (L{coordinator.scout_input_layer}) Calls      : {tel.scout_invocations} (avg {tel.total_scout_ms/max(1,tel.scout_invocations):.3f} ms/token GPU)")
    if tel.mid_checks > 0:
        print(
            f"MidGuard (L{coordinator.mid_guard_layer}) Checks/Trig : {tel.mid_checks} checks / {tel.mid_triggers} triggers "
            f"({100.0*tel.mid_triggers/max(1,tel.mid_checks):.1f}%, {tel.total_mid_ms/max(1,tel.mid_triggers):.3f} ms/trig)"
        )
    print(
        f"DriftGuard (L{coordinator.drift_guard_layer}) Check/Trg : {tel.drift_checks} checks / {tel.drift_triggers} triggers "
        f"({100.0*tel.drift_triggers/max(1,tel.drift_checks):.1f}%, {tel.total_drift_ms/max(1,tel.drift_triggers):.3f} ms/trig)"
    )
    print(
        f"Async DMA Copies Issued         : {tel.prefetched_experts_copied} Scout + {tel.mid_patch_copies} MidGuard + "
        f"{tel.drift_patch_copies} DriftGuard | {tel.demand_miss_copies} sync misses"
    )
    print(f"PCIe Async Overlap Telemetry    : Total DMA={tel.total_dma_ms:.2f} ms | Exposed Wait={tel.total_exposed_wait_ms:.2f} ms | Exposed Miss={tel.total_exposed_miss_dma_ms:.2f} ms | Hidden={hidden_dma_ms:.2f} ms ({overlap_pct:.1f}% overlapped)")
    layer_hit_str = " | ".join(
        f"L{l}:{100.0*tel.per_layer_decode_hits[l]/max(1,tel.per_layer_decode_lookups[l]):.1f}%"
        for l in coordinator.target_layers
    )
    print(f"Per-Layer Decode Hit Rate       : {layer_hit_str}")


if __name__ == "__main__":
    main()

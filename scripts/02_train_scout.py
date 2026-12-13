"""
Stage 2: Train 3-Stage Lookahead Cascade on multi-tap traces in scout_dataset.pt.

Architecture (WideLinearSkip):
    Input (2048 hidden state) -> LayerNorm(2048)
      -> Main Branch : Linear(2048, H) -> GELU -> Dropout -> Linear(H, L * 64)
      -> Linear Skip : 0.5 * Linear(2048, L * 64, bias=False)
      -> Output      : [batch, L, 64] multi-label expert log-odds

Three Cascade Predictors Trained on 24k Multi-Tap Corpus:
    1. ScoutNet   (Layer 1  -> Layers 2..15, 14 layers)
    2. MidGuard   (Layer 6  -> Layers 8..15,  8 layers)
    3. DriftGuard (Layer 11 -> Layers 13..15, 3 layers)

Outputs:
    - checkpoints/[instruct/]scout_net.pt
    - checkpoints/[instruct/]drift_guard.pt (includes MidGuard + DriftGuard)
    - assets/scout_training_metrics[_instruct].png
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(REPO_ROOT, "checkpoints", "scout_dataset.pt")
CHECKPOINT_PATH = os.path.join(REPO_ROOT, "checkpoints", "scout_net.pt")
DRIFT_PATH = os.path.join(REPO_ROOT, "checkpoints", "drift_guard.pt")
PLOT_PATH = os.path.join(REPO_ROOT, "assets", "scout_training_metrics.png")
os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)

SEED = 42
EPOCHS = 55
GUARD_EPOCHS = 40
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 2e-2
DROPOUT = 0.25
HIDDEN_DIM = 640
GUARD_HIDDEN_DIM = 384
NOISE_STD = 0.06
POS_WEIGHT = 1.35
EVAL_BUDGETS = (8, 12, 16)
EVAL_INTERVAL = 5


class ScoutNet(nn.Module):
    """Multi-layer expert predictor with GELU bottleneck and direct linear router skip."""

    def __init__(
        self,
        input_dim: int = 2048,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = 14,
        num_experts: int = 64,
        dropout: float = DROPOUT,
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


def make_sequence_aware_split(
    num_tokens: int,
    num_blocks: int = 62,
    val_mod: int = 7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create a sequence-aware (~85/15) contiguous-chunk train/val split stratified evenly
    across the dataset so:
      1. Adjacent tokens from the same sequence chunk stay together (no local leakage).
      2. All domains (coding, math, creative, factual, wikitext) appear in both splits.
    """
    block_size = num_tokens // num_blocks
    train_indices: list[torch.Tensor] = []
    val_indices: list[torch.Tensor] = []

    for b in range(num_blocks):
        start = b * block_size
        end = num_tokens if b == num_blocks - 1 else (b + 1) * block_size
        idx = torch.arange(start, end, dtype=torch.long)
        if b % val_mod == (val_mod - 1):
            val_indices.append(idx)
        else:
            train_indices.append(idx)

    return torch.cat(train_indices), torch.cat(val_indices)


@torch.inference_mode()
def compute_recall_at_k(
    logits: torch.Tensor,
    targets: torch.Tensor,
    budgets: tuple[int, ...] = EVAL_BUDGETS,
    top_k_true: float = 8.0,
) -> dict[int, torch.Tensor]:
    """
    Compute per-layer Recall@K: fraction of the 8 ground-truth active experts per layer
    captured within ScoutNet's top-K predicted expert logits.

    Returns:
        dict mapping K -> tensor of shape [12] (recall per layer 4..15).
    """
    recalls: dict[int, torch.Tensor] = {}
    for k in budgets:
        topk_idx = torch.topk(logits, k=k, dim=-1).indices  # [N, 12, K]
        hits = torch.gather(targets, dim=-1, index=topk_idx).sum(dim=-1)  # [N, 12]
        recalls[k] = (hits / top_k_true).mean(dim=0)  # [12]
    return recalls


@torch.inference_mode()
def benchmark_single_token_latency(model: nn.Module, device: torch.device, input_dim: int = 2048) -> tuple[float, float]:
    """
    Benchmark single-token ([1, 2048]) inference latency on CUDA in microseconds.
    Measures both:
      - CUDA Event pure GPU kernel execution latency
      - End-to-end Python dispatch + GPU wall-clock latency
    """
    model.eval()
    x_one = torch.randn(1, input_dim, device=device, dtype=torch.float32)

    # Warmup kernels & allocator
    for _ in range(500):
        _ = model(x_one)
    torch.cuda.synchronize()

    iters = 2000
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)

    t0 = time.perf_counter()
    start_evt.record()
    for _ in range(iters):
        _ = model(x_one)
    end_evt.record()
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    cuda_us = (start_evt.elapsed_time(end_evt) * 1000.0) / iters  # ms -> us
    wall_us = ((t1 - t0) * 1e6) / iters
    return cuda_us, wall_us


def save_training_plot(
    epochs_axis: list[int],
    train_losses: list[float],
    val_losses: list[float],
    eval_epochs: list[int],
    recall_history: dict[int, list[float]],
    scout_per_layer_r12: list[float],
    cascade_per_layer_r12: list[float],
    static_per_layer_r12: list[float],
    target_layers: list[int],
    model_label: str = "OLMoE-1B-7B",
) -> None:
    """Plot training/val BCE loss, Recall@K trajectories, and 3-Stage Cascade vs ScoutNet per-layer recall."""
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0), dpi=150)

    # Panel 1: BCE Loss
    ax = axes[0]
    ax.plot(epochs_axis, train_losses, label="Train BCE Loss", linewidth=2.0, color="#1f77b4")
    ax.plot(epochs_axis, val_losses, label="Val BCE Loss", linewidth=2.0, color="#ff7f0e")
    ax.set_title("ScoutNet Training & Validation Loss", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted BCEWithLogitsLoss")
    ax.legend()

    # Panel 2: Validation Recall@K over epochs
    ax = axes[1]
    colors = {8: "#d62728", 12: "#2ca02c", 16: "#9467bd"}
    static_mean_12 = sum(static_per_layer_r12) / max(1, len(static_per_layer_r12))
    for k in EVAL_BUDGETS:
        vals_pct = [v * 100.0 for v in recall_history[k]]
        ax.plot(eval_epochs, vals_pct, marker="o", linewidth=2.0, color=colors[k], label=f"ScoutNet Recall@{k}")
    ax.axhline(
        static_mean_12 * 100.0,
        linestyle="--",
        linewidth=1.4,
        color="#7f7f7f",
        label=f"Static Popularity R@12 ({static_mean_12*100:.1f}%)",
    )
    ax.set_title("Validation Cache Recall@K Trajectory (L2..L15)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Expert Cache Hit Rate (%)")
    ax.set_ylim(25, 100)
    ax.legend(fontsize=8.2, loc="center right")

    # Panel 3: Per-layer depth decay (L2 -> L15): Static vs ScoutNet(L1) vs 3-Stage Cascade
    ax = axes[2]
    ax.plot(target_layers, [v * 100.0 for v in static_per_layer_r12], marker="^", linestyle="--", linewidth=1.8, color="#d95f02", label="Static Freq R@12")
    ax.plot(target_layers, [v * 100.0 for v in scout_per_layer_r12], marker="s", linewidth=2.0, color="#2b8cbe", label="ScoutNet Only (L1 Tap)")
    ax.plot(target_layers, [v * 100.0 for v in cascade_per_layer_r12], marker="o", linewidth=2.4, color="#1b9e77", label="3-Stage Cascade (L1+L6+L11)")
    ax.axvline(6, color="#2b8cbe", linestyle=":", alpha=0.6)
    ax.axvline(11, color="#1b9e77", linestyle=":", alpha=0.6)
    ax.set_title("Per-Layer Recall@12 Across Depth (L2 -> L15)", fontsize=11, fontweight="bold")
    ax.set_xlabel("OLMoE Transformer Layer Index")
    ax.set_ylabel("Validation Recall@12 (%)")
    ax.set_xticks(target_layers)
    ax.set_ylim(25, 100)
    ax.legend(fontsize=8.2, loc="center left")

    fig.suptitle(f"PreGate Stage 2: 3-Stage Lookahead Cascade ({model_label})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    plt.close(fig)


def train_guard_predictor(
    name: str,
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_va: torch.Tensor,
    Y_va: torch.Tensor,
    prior_va_logits: torch.Tensor,
    num_layers: int,
    device: torch.device,
    epochs: int = GUARD_EPOCHS,
    hidden_dim: int = GUARD_HIDDEN_DIM,
    fuse_weight: float = 0.78,
) -> tuple[ScoutNet, dict[str, Any], torch.Tensor]:
    """Train MidGuard (L6) or DriftGuard (L11) micro-refiner with noise & pos_weight."""
    torch.manual_seed(SEED)
    net = ScoutNet(
        input_dim=X_tr.shape[1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_experts=Y_tr.shape[-1],
        dropout=0.20,
        arch="wide_skip",
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([POS_WEIGHT], device=device))

    best_r12 = -1.0
    best_state: dict[str, torch.Tensor] = {}
    n_tr = X_tr.shape[0]
    t0 = time.perf_counter()

    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n_tr, device=device)
        for st in range(0, n_tr, BATCH_SIZE):
            idx = perm[st : st + BATCH_SIZE]
            xb = X_tr[idx]
            xb = xb + (NOISE_STD * 0.8) * xb.std(dim=-1, keepdim=True) * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True)
            loss = crit(net(xb), Y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()

        net.eval()
        with torch.inference_mode():
            va_logits = net(X_va)
            r12 = compute_recall_at_k(va_logits, Y_va, budgets=(12,))[12].mean().item()
            if r12 > best_r12:
                best_r12 = r12
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    net.eval()
    with torch.inference_mode():
        guard_va = net(X_va)
        fused_va = fuse_weight * guard_va + (1.0 - fuse_weight) * prior_va_logits
        prior_rec = compute_recall_at_k(prior_va_logits, Y_va)
        guard_rec = compute_recall_at_k(guard_va, Y_va)
        fused_rec = compute_recall_at_k(fused_va, Y_va)
    us, _ = benchmark_single_token_latency(net, device, input_dim=X_tr.shape[1])

    print(
        f"Trained {name:10s} ({sum(p.numel() for p in net.parameters()):,} params, {us:.1f} us) in {time.perf_counter() - t0:.2f}s | "
        f"R@12: Prior={prior_rec[12].mean().item()*100:.2f}% -> Solo={guard_rec[12].mean().item()*100:.2f}% -> Fused={fused_rec[12].mean().item()*100:.2f}% | "
        f"R@16 Fused={fused_rec[16].mean().item()*100:.2f}%"
    )
    info = {
        "config": {
            "input_dim": int(X_tr.shape[1]),
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "num_experts": int(Y_tr.shape[-1]),
            "dropout": 0.20,
            "skip_scale": 0.5,
            "arch": "wide_skip",
        },
        "model_state_dict": best_state,
        "fuse_weight": fuse_weight,
        "prior_r12": float(prior_rec[12].mean().item()),
        "guard_r12": float(guard_rec[12].mean().item()),
        "fused_r12": float(fused_rec[12].mean().item()),
        "fused_r16": float(fused_rec[16].mean().item()),
        "single_token_cuda_us": us,
    }
    return net, info, fused_va


def main() -> None:
    global DATASET_PATH, CHECKPOINT_PATH, DRIFT_PATH, PLOT_PATH
    parser = argparse.ArgumentParser(description="PreGate Stage 2: 3-Stage Lookahead Cascade Training")
    parser.add_argument("--model", type=str, default="base", choices=["base", "instruct"], help="Model variant to train")
    args = parser.parse_args()
    if args.model == "instruct":
        DATASET_PATH = os.path.join(REPO_ROOT, "checkpoints", "instruct", "scout_dataset.pt")
        CHECKPOINT_PATH = os.path.join(REPO_ROOT, "checkpoints", "instruct", "scout_net.pt")
        DRIFT_PATH = os.path.join(REPO_ROOT, "checkpoints", "instruct", "drift_guard.pt")
        PLOT_PATH = os.path.join(REPO_ROOT, "assets", "scout_training_metrics_instruct.png")
        os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
        os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)

    torch.manual_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Stage 2 ScoutNet training.")
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")

    # ------------------------------------------------------------------
    # 1. Load scout_dataset.pt & Sequence-Aware 85/15 Train/Val Split
    # ------------------------------------------------------------------
    payload = torch.load(DATASET_PATH, map_location="cpu", weights_only=True)
    X_cpu = payload["X"]
    X_mid_cpu = payload.get("X_mid")
    X_deep_cpu = payload.get("X_deep")
    Y_cpu = payload["Y"]
    meta = payload.get("meta", {})
    num_tokens, input_dim = X_cpu.shape
    num_layers, num_experts = Y_cpu.shape[1], Y_cpu.shape[2]
    target_layers = meta.get("target_layers", list(range(2, 2 + num_layers)))
    scout_input_layer = int(meta.get("scout_input_layer", 1))
    num_sequences = int(meta.get("num_sequences", 118))

    train_idx, val_idx = make_sequence_aware_split(num_tokens, num_blocks=num_sequences, val_mod=7)

    X_train = X_cpu[train_idx].to(device=device, dtype=torch.float32)
    Y_train = Y_cpu[train_idx].to(device=device, dtype=torch.float32)
    X_val = X_cpu[val_idx].to(device=device, dtype=torch.float32)
    Y_val = Y_cpu[val_idx].to(device=device, dtype=torch.float32)

    print("=" * 72)
    print(f"STAGE 2: 3-STAGE CASCADE TRAINING ({meta.get('model_id', args.model)})")
    print("=" * 72)
    print(f"Dataset loaded         : {DATASET_PATH} ({num_tokens} tokens, L{target_layers[0]}..L{target_layers[-1]}, {num_experts} experts)")
    print(f"Sequence-aware split   : Train={len(train_idx)} ({len(train_idx)/num_tokens*100:.1f}%), Val={len(val_idx)} ({len(val_idx)/num_tokens*100:.1f}%)")

    train_freq = Y_train.mean(dim=0, keepdim=True).expand(len(val_idx), -1, -1)
    static_recalls = compute_recall_at_k(train_freq, Y_val)
    static_baseline = {k: static_recalls[k].mean().item() for k in EVAL_BUDGETS}
    print(
        "Static frequency baseline (Val): "
        + " | ".join(f"Recall@{k}={static_baseline[k]*100:.2f}%" for k in EVAL_BUDGETS)
    )

    # ------------------------------------------------------------------
    # 2. Initialize WideLinearSkip ScoutNet & Measure Latency
    # ------------------------------------------------------------------
    model = ScoutNet(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        num_layers=num_layers,
        num_experts=num_experts,
        dropout=DROPOUT,
        arch="wide_skip",
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"ScoutNet (L{scout_input_layer} Tap)     : {total_params:,} params ({total_params * 4 / (1024**2):.2f} MB FP32)")

    cuda_us, wall_us = benchmark_single_token_latency(model, device, input_dim=input_dim)
    print(f"Single-token latency   : {cuda_us:.2f} us (CUDA kernel) | {wall_us:.2f} us (Python+CUDA wall)")
    print("-" * 72)

    # ------------------------------------------------------------------
    # 3. Train ScoutNet (L1 -> L2..L15) with Feature Noise + Pos-Weight
    # ------------------------------------------------------------------
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([POS_WEIGHT], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    epochs_axis: list[int] = []
    train_losses: list[float] = []
    val_losses: list[float] = []
    eval_epochs: list[int] = []
    recall_history: dict[int, list[float]] = {k: [] for k in EVAL_BUDGETS}

    best_score = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] = {}
    best_per_layer: dict[int, torch.Tensor] = {}

    n_train = X_train.shape[0]
    t_train_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        epoch_loss_sum = 0.0

        for start in range(0, n_train, BATCH_SIZE):
            batch_idx = perm[start : start + BATCH_SIZE]
            xb = X_train[batch_idx]
            xb = xb + NOISE_STD * xb.std(dim=-1, keepdim=True) * torch.randn_like(xb)
            yb = Y_train[batch_idx]

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            epoch_loss_sum += loss.item() * xb.shape[0]

        scheduler.step()
        train_loss = epoch_loss_sum / n_train

        model.eval()
        with torch.inference_mode():
            val_logits = model(X_val)
            val_loss = criterion(val_logits, Y_val).item()
            recalls = compute_recall_at_k(val_logits, Y_val)

        epochs_axis.append(epoch)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        r12_overall = recalls[12].mean().item()
        if (r12_overall > best_score) or (r12_overall == best_score and val_loss < best_val_loss):
            best_score = r12_overall
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_per_layer = {k: v.detach().cpu().clone() for k, v in recalls.items()}

        if epoch == 1 or epoch % EVAL_INTERVAL == 0 or epoch == EPOCHS:
            eval_epochs.append(epoch)
            for k in EVAL_BUDGETS:
                recall_history[k].append(recalls[k].mean().item())

            r8_all = recalls[8].mean().item() * 100.0
            r12_all = recalls[12].mean().item() * 100.0
            r16_all = recalls[16].mean().item() * 100.0
            r12_first, r12_last = recalls[12][0].item() * 100.0, recalls[12][-1].item() * 100.0
            print(
                f"Epoch {epoch:2d}/{EPOCHS} | Train={train_loss:.4f} Val={val_loss:.4f} | "
                f"R@8={r8_all:.2f}% | R@12={r12_all:.2f}% (L{target_layers[0]}:{r12_first:.1f}% -> L{target_layers[-1]}:{r12_last:.1f}%) | "
                f"R@16={r16_all:.2f}%"
            )

    train_elapsed = time.perf_counter() - t_train_start

    model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
    model.eval()
    with torch.inference_mode():
        best_val_logits = model(X_val)

    cascade_per_layer_r12 = best_per_layer[12].clone()

    # ------------------------------------------------------------------
    # 4. Train Stage 2 (MidGuard @ L6) & Stage 3 (DriftGuard @ L11)
    # ------------------------------------------------------------------
    guard_payload: dict[str, Any] = {}
    if X_mid_cpu is not None and X_deep_cpu is not None:
        print("-" * 72)
        mid_target_layers = [l for l in range(8, 16) if l in target_layers]
        drift_target_layers = [l for l in (13, 14, 15) if l in target_layers]
        mid_off = target_layers.index(mid_target_layers[0])
        drift_off = target_layers.index(drift_target_layers[0])
        drift_rel_in_mid = mid_target_layers.index(drift_target_layers[0])

        X_mid_tr = X_mid_cpu[train_idx].to(device=device, dtype=torch.float32)
        X_mid_va = X_mid_cpu[val_idx].to(device=device, dtype=torch.float32)
        X_deep_tr = X_deep_cpu[train_idx].to(device=device, dtype=torch.float32)
        X_deep_va = X_deep_cpu[val_idx].to(device=device, dtype=torch.float32)

        cos_mid = F.cosine_similarity(X_cpu.float(), X_mid_cpu.float(), dim=-1)
        cos_deep = F.cosine_similarity(X_cpu.float(), X_deep_cpu.float(), dim=-1)
        mid_thresh = float(torch.quantile(cos_mid, 0.70).item())
        drift_thresh = float(torch.quantile(cos_deep, 0.70).item())

        _, mid_info, mid_fused_va = train_guard_predictor(
            name="MidGuard(L6)",
            X_tr=X_mid_tr,
            Y_tr=Y_train[:, mid_off:, :],
            X_va=X_mid_va,
            Y_va=Y_val[:, mid_off:, :],
            prior_va_logits=best_val_logits[:, mid_off:, :],
            num_layers=len(mid_target_layers),
            device=device,
            fuse_weight=0.75,
        )
        _, dg_info, dg_fused_va = train_guard_predictor(
            name="DriftGuard(L11)",
            X_tr=X_deep_tr,
            Y_tr=Y_train[:, drift_off:, :],
            X_va=X_deep_va,
            Y_va=Y_val[:, drift_off:, :],
            prior_va_logits=mid_fused_va[:, drift_rel_in_mid:, :],
            num_layers=len(drift_target_layers),
            device=device,
            fuse_weight=0.80,
        )

        # Stitch full L2..L15 cascade validation logits to verify overall R@8, R@12, R@16
        cascade_va_logits = best_val_logits.clone()
        cascade_va_logits[:, mid_off:, :] = mid_fused_va
        cascade_va_logits[:, drift_off:, :] = dg_fused_va
        cascade_recalls = compute_recall_at_k(cascade_va_logits, Y_val)
        cascade_per_layer_r12 = cascade_recalls[12].cpu()

        print(
            f"3-Stage Cascade OVERALL Val: "
            f"R@8={cascade_recalls[8].mean().item()*100:.2f}% | "
            f"R@12={cascade_recalls[12].mean().item()*100:.2f}% | "
            f"R@16={cascade_recalls[16].mean().item()*100:.2f}% "
            f"(mid_cos p70={mid_thresh:.4f}, drift_cos p70={drift_thresh:.4f})"
        )

        guard_payload = {
            "mid_guard_layer": int(meta.get("mid_guard_layer", 6)),
            "mid_target_layers": mid_target_layers,
            "mid_threshold": mid_thresh,
            "mid_guard": mid_info,
            "drift_guard_layer": int(meta.get("drift_guard_layer", 11)),
            "drift_target_layers": drift_target_layers,
            "drift_threshold": drift_thresh,
            "model_state_dict": dg_info["model_state_dict"],
            "config": dg_info["config"],
            "fuse_weight": dg_info["fuse_weight"],
            "metrics": {
                "cascade_r8": float(cascade_recalls[8].mean().item()),
                "cascade_r12": float(cascade_recalls[12].mean().item()),
                "cascade_r16": float(cascade_recalls[16].mean().item()),
                "mid_r12_fused": mid_info["fused_r12"],
                "drift_r12_fused": dg_info["fused_r12"],
            },
        }
        torch.save(guard_payload, DRIFT_PATH)
        print(f"Saved cascade guards : {os.path.abspath(DRIFT_PATH)} ({os.path.getsize(DRIFT_PATH)/(1024**2):.2f} MB)")

    print("\n" + "=" * 72)
    print(f"BEST CHECKPOINT SUMMARY (Epoch {best_epoch}, Val BCE={best_val_loss:.4f}, Time={train_elapsed:.2f}s)")
    print("=" * 72)
    for k in EVAL_BUDGETS:
        overall = best_per_layer[k].mean().item() * 100.0
        gain = overall - static_baseline[k] * 100.0
        print(
            f"  ScoutNet Recall@{k:<2d} : {overall:6.2f}% "
            f"(+{gain:.2f}% over static frequency baseline; "
            f"L{target_layers[0]}={best_per_layer[k][0].item()*100:.2f}% -> L{target_layers[-1]}={best_per_layer[k][-1].item()*100:.2f}%)"
        )

    print("\nPer-Layer Validation Recall Breakdown (ScoutNet vs 3-Stage Cascade @ R12):")
    print("  Layer | Static R@12 | ScoutNet R@12 | Cascade R@12 | Scout R@16")
    print("  ------+-------------+---------------+--------------+-----------")
    for idx, layer_num in enumerate(target_layers):
        st12 = static_recalls[12][idx].item() * 100.0
        sc12 = best_per_layer[12][idx].item() * 100.0
        ca12 = cascade_per_layer_r12[idx].item() * 100.0
        sc16 = best_per_layer[16][idx].item() * 100.0
        print(f"   L{layer_num:2d}  |   {st12:6.2f}%   |    {sc12:6.2f}%    |    {ca12:6.2f}%   |   {sc16:6.2f}%")

    checkpoint_payload = {
        "model_state_dict": best_state_dict,
        "config": {
            "input_dim": input_dim,
            "hidden_dim": HIDDEN_DIM,
            "num_layers": num_layers,
            "num_experts": num_experts,
            "dropout": DROPOUT,
            "skip_scale": 0.5,
            "arch": "wide_skip",
            "scout_input_layer": scout_input_layer,
            "target_layers": target_layers,
        },
        "metrics": {
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "overall_recall": {k: best_per_layer[k].mean().item() for k in EVAL_BUDGETS},
            "per_layer_recall": {k: best_per_layer[k].tolist() for k in EVAL_BUDGETS},
            "cascade_per_layer_r12": cascade_per_layer_r12.tolist(),
            "static_baseline": static_baseline,
            "single_token_cuda_us": cuda_us,
            "single_token_wall_us": wall_us,
        },
    }
    torch.save(checkpoint_payload, CHECKPOINT_PATH)

    save_training_plot(
        epochs_axis=epochs_axis,
        train_losses=train_losses,
        val_losses=val_losses,
        eval_epochs=eval_epochs,
        recall_history=recall_history,
        scout_per_layer_r12=best_per_layer[12].tolist(),
        cascade_per_layer_r12=cascade_per_layer_r12.tolist(),
        static_per_layer_r12=static_recalls[12].tolist(),
        target_layers=target_layers,
        model_label=meta.get("model_id", args.model),
    )

    print(f"\nSaved checkpoint : {os.path.abspath(CHECKPOINT_PATH)} ({os.path.getsize(CHECKPOINT_PATH)/(1024**2):.2f} MB)")
    print(f"Saved plot       : {os.path.abspath(PLOT_PATH)} ({os.path.getsize(PLOT_PATH)/1024:.1f} KB)")


if __name__ == "__main__":
    main()

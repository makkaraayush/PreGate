"""
Stage 2: Train ScoutNet (AI #2, Layer 3 Lookahead Expert Prefetcher) on scout_dataset.pt.

Architecture:
    Input (2048, Layer 3 hidden state)
      -> LayerNorm(2048)
      -> Linear(2048, 512) -> GELU -> Dropout(0.15)
      -> Linear(512, 12 * 64) -> reshape(-1, 12, 64)

Outputs:
    - scout_net.pt              : Best checkpoint weights + architecture config & metrics
    - scout_training_metrics.png: Training/validation loss, Recall@K curves, & per-layer decay
"""

from __future__ import annotations

import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(REPO_ROOT, "checkpoints", "scout_dataset.pt")
CHECKPOINT_PATH = os.path.join(REPO_ROOT, "checkpoints", "scout_net.pt")
PLOT_PATH = os.path.join(REPO_ROOT, "assets", "scout_training_metrics.png")
os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)

SEED = 42
EPOCHS = 40
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 1e-2
DROPOUT = 0.15
HIDDEN_DIM = 512
EVAL_BUDGETS = (8, 12, 16)
EVAL_INTERVAL = 5


class ScoutNet(nn.Module):
    """Lightweight 2-layer MLP predicting top-8 expert activity for Layers 4..15 from Layer 3."""

    def __init__(
        self,
        input_dim: int = 2048,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = 12,
        num_experts: int = 64,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_experts = num_experts

        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_layers * num_experts),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(x)
        return logits.view(-1, self.num_layers, self.num_experts)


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
    final_per_layer: dict[int, list[float]],
    static_baseline: dict[int, float],
    target_layers: list[int],
) -> None:
    """Plot training/val BCE loss, Recall@K trajectories, and final per-layer depth decay."""
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), dpi=150)

    # Panel 1: BCE Loss
    ax = axes[0]
    ax.plot(epochs_axis, train_losses, label="Train BCE Loss", linewidth=2.0, color="#1f77b4")
    ax.plot(epochs_axis, val_losses, label="Val BCE Loss", linewidth=2.0, color="#ff7f0e")
    ax.set_title("ScoutNet Training & Validation Loss", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCEWithLogitsLoss")
    ax.legend()

    # Panel 2: Validation Recall@K over epochs
    ax = axes[1]
    colors = {8: "#d62728", 12: "#2ca02c", 16: "#9467bd"}
    for k in EVAL_BUDGETS:
        vals_pct = [v * 100.0 for v in recall_history[k]]
        ax.plot(eval_epochs, vals_pct, marker="o", linewidth=2.0, color=colors[k], label=f"ScoutNet Recall@{k}")
        ax.axhline(
            static_baseline[k] * 100.0,
            linestyle="--",
            linewidth=1.2,
            color=colors[k],
            alpha=0.55,
            label=f"Static Top-{k} ({static_baseline[k]*100:.1f}%)",
        )
    ax.set_title("Validation Cache Hit Rate (Recall@K)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Expert Cache Hit Rate (%)")
    ax.set_ylim(30, 100)
    ax.legend(fontsize=8, loc="lower right")

    # Panel 3: Per-layer depth decay (Layers 4 -> 15)
    ax = axes[2]
    for k in EVAL_BUDGETS:
        layer_pcts = [v * 100.0 for v in final_per_layer[k]]
        ax.plot(target_layers, layer_pcts, marker="s", linewidth=2.0, color=colors[k], label=f"Recall@{k}")
    ax.set_title("Predictability Decay Across Depth (L4 -> L15)", fontsize=11, fontweight="bold")
    ax.set_xlabel("OLMoE Transformer Layer Index")
    ax.set_ylabel("Validation Recall (%)")
    ax.set_xticks(target_layers)
    ax.set_ylim(30, 100)
    ax.legend(fontsize=9)

    fig.suptitle("PreGate Stage 2: ScoutNet Lookahead Expert Prefetcher (RTX 5080)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    plt.close(fig)


def main() -> None:
    global DATASET_PATH, CHECKPOINT_PATH, PLOT_PATH
    parser = argparse.ArgumentParser(description="PreGate Stage 2 ScoutNet Training")
    parser.add_argument("--model", type=str, default="base", choices=["base", "instruct"], help="Model variant to train ScoutNet for")
    args = parser.parse_args()
    if args.model == "instruct":
        DATASET_PATH = os.path.join(REPO_ROOT, "checkpoints", "instruct", "scout_dataset.pt")
        CHECKPOINT_PATH = os.path.join(REPO_ROOT, "checkpoints", "instruct", "scout_net.pt")
        PLOT_PATH = os.path.join(REPO_ROOT, "assets", "scout_training_metrics_instruct.png")
        os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
        os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)

    torch.manual_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Stage 2 ScoutNet training & latency benchmarking.")
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")

    # ------------------------------------------------------------------
    # 1. Load scout_dataset.pt & Sequence-Aware 85/15 Train/Val Split
    # ------------------------------------------------------------------
    payload = torch.load(DATASET_PATH, map_location="cpu", weights_only=True)
    X_cpu = payload["X"]  # [10164, 2048] float16
    Y_cpu = payload["Y"]  # [10164, 12, 64] float32
    meta = payload.get("meta", {})
    num_tokens, input_dim = X_cpu.shape
    num_layers, num_experts = Y_cpu.shape[1], Y_cpu.shape[2]
    target_layers = meta.get("target_layers", list(range(4, 4 + num_layers)))
    num_sequences = int(meta.get("num_sequences", 62))

    train_idx, val_idx = make_sequence_aware_split(num_tokens, num_blocks=num_sequences, val_mod=7)

    # Cast X to float32 on CUDA for numerically stable training & microsecond eval
    X_train = X_cpu[train_idx].to(device=device, dtype=torch.float32)
    Y_train = Y_cpu[train_idx].to(device=device, dtype=torch.float32)
    X_val = X_cpu[val_idx].to(device=device, dtype=torch.float32)
    Y_val = Y_cpu[val_idx].to(device=device, dtype=torch.float32)

    print("=" * 72)
    print("STAGE 2: SCOUTNET LOOKAHEAD PREFETCHER TRAINING")
    print("=" * 72)
    print(f"Dataset loaded         : {DATASET_PATH} ({num_tokens} tokens, {num_layers} layers, {num_experts} experts)")
    print(f"Sequence-aware split   : Train={len(train_idx)} ({len(train_idx)/num_tokens*100:.1f}%), "
          f"Val={len(val_idx)} ({len(val_idx)/num_tokens*100:.1f}%)")

    # Compute a static popularity baseline (most frequently used experts per layer in Train)
    # so we can quantify how much dynamic input-conditioned routing ScoutNet learns.
    train_freq = Y_train.mean(dim=0, keepdim=True).expand(len(val_idx), -1, -1)
    static_recalls = compute_recall_at_k(train_freq, Y_val)
    static_baseline = {k: static_recalls[k].mean().item() for k in EVAL_BUDGETS}
    print(
        "Static frequency baseline (Val): "
        + " | ".join(f"Recall@{k}={static_baseline[k]*100:.2f}%" for k in EVAL_BUDGETS)
    )

    # ------------------------------------------------------------------
    # 2. Initialize ScoutNet & Measure Single-Token Latency
    # ------------------------------------------------------------------
    model = ScoutNet(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        num_layers=num_layers,
        num_experts=num_experts,
        dropout=DROPOUT,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"ScoutNet parameters    : {total_params:,} total ({trainable_params:,} trainable, "
          f"{total_params * 4 / (1024**2):.2f} MB FP32)")

    cuda_us, wall_us = benchmark_single_token_latency(model, device, input_dim=input_dim)
    print(f"Single-token latency   : {cuda_us:.2f} us (CUDA kernel) | {wall_us:.2f} us (Python+CUDA wall)")
    print("-" * 72)

    # ------------------------------------------------------------------
    # 3. Training Loop (40 Epochs, AdamW + CosineAnnealingLR + BCEWithLogitsLoss)
    # ------------------------------------------------------------------
    criterion = nn.BCEWithLogitsLoss()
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
            yb = Y_train[batch_idx]

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            epoch_loss_sum += loss.item() * xb.shape[0]

        scheduler.step()
        train_loss = epoch_loss_sum / n_train

        # Evaluate validation loss every epoch; print Recall@K every 5 epochs (plus Epoch 1)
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
            r8_l4, r8_l15 = recalls[8][0].item() * 100.0, recalls[8][-1].item() * 100.0
            r12_l4, r12_l15 = recalls[12][0].item() * 100.0, recalls[12][-1].item() * 100.0
            r16_l4, r16_l15 = recalls[16][0].item() * 100.0, recalls[16][-1].item() * 100.0
            lr_now = scheduler.get_last_lr()[0]

            print(
                f"Epoch {epoch:2d}/{EPOCHS} | LR={lr_now:.2e} | "
                f"Train={train_loss:.4f} Val={val_loss:.4f} | "
                f"R@8={r8_all:.2f}% (L4:{r8_l4:.1f}% / L15:{r8_l15:.1f}%) | "
                f"R@12={r12_all:.2f}% (L4:{r12_l4:.1f}% / L15:{r12_l15:.1f}%) | "
                f"R@16={r16_all:.2f}% (L4:{r16_l4:.1f}% / L15:{r16_l15:.1f}%)"
            )

    train_elapsed = time.perf_counter() - t_train_start

    # ------------------------------------------------------------------
    # 4. Report Best Checkpoint Per-Layer Breakdown & Save Artifacts
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print(f"BEST CHECKPOINT SUMMARY (Epoch {best_epoch}, Val BCE={best_val_loss:.4f}, Time={train_elapsed:.2f}s)")
    print("=" * 72)
    for k in EVAL_BUDGETS:
        overall = best_per_layer[k].mean().item() * 100.0
        gain = overall - static_baseline[k] * 100.0
        print(
            f"  Overall Recall@{k:<2d}: {overall:6.2f}% "
            f"(+{gain:.2f}% over static frequency baseline; "
            f"L4={best_per_layer[k][0].item()*100:.2f}% -> L15={best_per_layer[k][-1].item()*100:.2f}%)"
        )

    print("\nPer-Layer Validation Recall Breakdown (Best Checkpoint):")
    print("  Layer | Recall@8 | Recall@12 | Recall@16 | VRAM Experts Saved @12")
    print("  ------+----------+-----------+-----------+-----------------------")
    for idx, layer_num in enumerate(target_layers):
        r8 = best_per_layer[8][idx].item() * 100.0
        r12 = best_per_layer[12][idx].item() * 100.0
        r16 = best_per_layer[16][idx].item() * 100.0
        print(f"   L{layer_num:2d}  |  {r8:5.2f}%  |   {r12:5.2f}%  |   {r16:5.2f}%  |  {64-12}/64 ({(64-12)/64*100:.1f}%)")

    checkpoint_payload = {
        "model_state_dict": best_state_dict,
        "config": {
            "input_dim": input_dim,
            "hidden_dim": HIDDEN_DIM,
            "num_layers": num_layers,
            "num_experts": num_experts,
            "dropout": DROPOUT,
            "scout_input_layer": meta.get("scout_input_layer", 3),
            "target_layers": target_layers,
        },
        "metrics": {
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "overall_recall": {k: best_per_layer[k].mean().item() for k in EVAL_BUDGETS},
            "per_layer_recall": {k: best_per_layer[k].tolist() for k in EVAL_BUDGETS},
            "static_baseline": static_baseline,
            "single_token_cuda_us": cuda_us,
            "single_token_wall_us": wall_us,
        },
    }
    torch.save(checkpoint_payload, CHECKPOINT_PATH)

    final_per_layer_lists = {k: best_per_layer[k].tolist() for k in EVAL_BUDGETS}
    save_training_plot(
        epochs_axis=epochs_axis,
        train_losses=train_losses,
        val_losses=val_losses,
        eval_epochs=eval_epochs,
        recall_history=recall_history,
        final_per_layer=final_per_layer_lists,
        static_baseline=static_baseline,
        target_layers=target_layers,
    )

    print(f"\nSaved checkpoint : {os.path.abspath(CHECKPOINT_PATH)} ({os.path.getsize(CHECKPOINT_PATH)/(1024**2):.2f} MB)")
    print(f"Saved plot       : {os.path.abspath(PLOT_PATH)} ({os.path.getsize(PLOT_PATH)/1024:.1f} KB)")


if __name__ == "__main__":
    main()

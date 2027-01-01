"""Visualizations: paired confusion matrices, learning curves, and aligned Topic EDA figure."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # Headless-safe backend for Colab / servers / Windows CLI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_paired_confusion_matrix(
    cm_raw: np.ndarray,
    cm_row_norm: np.ndarray,
    class_names: Sequence[str],
    title: str,
    save_path: str | Path,
    dpi: int = 150,
) -> Path:
    """Render one figure with two side-by-side panels: raw counts & row-normalized percentages.

    Uses separate color scales (counts vs. 0-100%). Rows with zero support appear blank/NA.
    """
    n = len(class_names)
    fig, (ax_raw, ax_norm) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    # Left panel: raw counts
    im_raw = ax_raw.imshow(cm_raw, interpolation="nearest", cmap="Blues")
    cbar_raw = fig.colorbar(im_raw, ax=ax_raw, fraction=0.046, pad=0.04)
    cbar_raw.set_label("Count", fontsize=10)
    ax_raw.set_title("Raw Counts", fontsize=12, fontweight="bold")
    ax_raw.set_xticks(range(n))
    ax_raw.set_yticks(range(n))
    ax_raw.set_xticklabels(class_names, rotation=20, ha="right")
    ax_raw.set_yticklabels(class_names)
    ax_raw.set_xlabel("Predicted class", fontsize=10)
    ax_raw.set_ylabel("Actual (gold) class", fontsize=10)

    raw_thresh = cm_raw.max() / 2.0 if cm_raw.size and cm_raw.max() > 0 else 0.5
    for i in range(n):
        for j in range(n):
            val = int(cm_raw[i, j])
            color = "white" if val > raw_thresh else "black"
            ax_raw.text(j, i, f"{val:,}", ha="center", va="center", color=color, fontsize=10)

    # Right panel: row-normalized percentages (fixed 0..100 scale, NaN -> blank/NA)
    masked_norm = np.ma.masked_invalid(cm_row_norm)
    cmap_norm = plt.cm.Greens.copy()
    cmap_norm.set_bad(color="#efefef")
    im_norm = ax_norm.imshow(
        masked_norm,
        interpolation="nearest",
        cmap=cmap_norm,
        vmin=0.0,
        vmax=100.0,
    )
    cbar_norm = fig.colorbar(im_norm, ax=ax_norm, fraction=0.046, pad=0.04)
    cbar_norm.set_label("Row % (0–100)", fontsize=10)
    ax_norm.set_title("Row-Normalized Percentages (%)", fontsize=12, fontweight="bold")
    ax_norm.set_xticks(range(n))
    ax_norm.set_yticks(range(n))
    ax_norm.set_xticklabels(class_names, rotation=20, ha="right")
    ax_norm.set_yticklabels(class_names)
    ax_norm.set_xlabel("Predicted class", fontsize=10)
    ax_norm.set_ylabel("Actual (gold) class", fontsize=10)

    for i in range(n):
        for j in range(n):
            val = cm_row_norm[i, j]
            if np.isnan(val):
                ax_norm.text(j, i, "NA", ha="center", va="center", color="#666666", fontsize=9)
            else:
                color = "white" if val > 55.0 else "black"
                ax_norm.text(j, i, f"{val:.1f}%", ha="center", va="center", color=color, fontsize=10)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_learning_curves(
    history_df: pd.DataFrame,
    save_path: str | Path,
    best_epoch: Optional[int] = None,
    dpi: int = 150,
) -> Path:
    """Plot losses and F1 metrics on separate axes/subplots, marking the best val epoch."""
    if history_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No learning history available", ha="center", va="center")
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return out

    epochs = history_df["epoch"].to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    ax_tot_loss, ax_comp_loss = axes[0]
    ax_e2e_f1, ax_mod_f1 = axes[1]

    def _mark_best(ax):
        if best_epoch is not None and best_epoch in set(epochs.tolist()):
            ax.axvline(
                best_epoch,
                color="#d62728",
                linestyle="--",
                linewidth=1.3,
                alpha=0.85,
                label=f"Best val epoch ({best_epoch})",
            )

    def _plot_col(ax, col: str, label: str, **kwargs):
        if col in history_df.columns:
            vals = pd.to_numeric(history_df[col], errors="coerce")
            if vals.notna().any():
                ax.plot(epochs, vals, marker="o", markersize=4, label=label, **kwargs)

    # Panel 1: Total loss (optimization train vs injection-free train eval vs val)
    _plot_col(ax_tot_loss, "train_opt_total_loss", "Train opt total loss (injection on)", color="#1f77b4")
    _plot_col(ax_tot_loss, "train_eval_total_loss", "Train eval total loss (no injection)", color="#17becf", linestyle=":")
    _plot_col(ax_tot_loss, "val_total_loss", "Validation total loss (no injection)", color="#ff7f0e")
    _mark_best(ax_tot_loss)
    ax_tot_loss.set_title("Total Loss over Epochs", fontweight="bold")
    ax_tot_loss.set_xlabel("Epoch")
    ax_tot_loss.set_ylabel("Loss")
    ax_tot_loss.grid(alpha=0.3)
    ax_tot_loss.legend(fontsize=8.5)

    # Panel 2: Component losses (mention & triplet)
    _plot_col(ax_comp_loss, "train_opt_mention_loss", "Train opt mention loss", color="#1f77b4")
    _plot_col(ax_comp_loss, "train_opt_triplet_loss", "Train opt triplet loss", color="#2ca02c")
    _plot_col(ax_comp_loss, "val_mention_loss", "Val mention loss", color="#ff7f0e", linestyle="--")
    _plot_col(ax_comp_loss, "val_triplet_loss", "Val triplet loss", color="#9467bd", linestyle="--")
    _mark_best(ax_comp_loss)
    ax_comp_loss.set_title("Component Losses (Mention & Triplet)", fontweight="bold")
    ax_comp_loss.set_xlabel("Epoch")
    ax_comp_loss.set_ylabel("Loss")
    ax_comp_loss.grid(alpha=0.3)
    ax_comp_loss.legend(fontsize=8.5)

    # Panel 3: End-to-end exact-triplet P / R / F1 (primary metric)
    _plot_col(ax_e2e_f1, "train_eval_e2e_micro_f1", "Train eval E2E F1 (no injection)", color="#17becf", linestyle=":")
    _plot_col(ax_e2e_f1, "val_e2e_micro_f1", "Val E2E exact-triplet F1", color="#d62728", linewidth=2.2)
    _plot_col(ax_e2e_f1, "val_e2e_micro_precision", "Val E2E precision", color="#1f77b4", alpha=0.75)
    _plot_col(ax_e2e_f1, "val_e2e_micro_recall", "Val E2E recall", color="#2ca02c", alpha=0.75)
    _mark_best(ax_e2e_f1)
    ax_e2e_f1.set_title("End-to-End Exact-Triplet Metrics (No Injection)", fontweight="bold")
    ax_e2e_f1.set_xlabel("Epoch")
    ax_e2e_f1.set_ylabel("Score")
    ax_e2e_f1.set_ylim(-0.02, 1.02)
    ax_e2e_f1.grid(alpha=0.3)
    ax_e2e_f1.legend(fontsize=8.5)

    # Panel 4: Module macro-F1 (mention foreground & triplet valid-class, injection-free)
    _plot_col(ax_mod_f1, "train_eval_mention_fg_macro_f1", "Train eval Mention fg macro-F1", color="#1f77b4", linestyle=":")
    _plot_col(ax_mod_f1, "val_mention_fg_macro_f1", "Val Mention fg macro-F1", color="#1f77b4")
    _plot_col(ax_mod_f1, "train_eval_triplet_valid_macro_f1", "Train eval Triplet valid macro-F1", color="#2ca02c", linestyle=":")
    _plot_col(ax_mod_f1, "val_triplet_valid_macro_f1", "Val Triplet valid macro-F1", color="#2ca02c")
    _mark_best(ax_mod_f1)
    ax_mod_f1.set_title("Module Macro-F1 Scores (No Injection)", fontweight="bold")
    ax_mod_f1.set_xlabel("Epoch")
    ax_mod_f1.set_ylabel("Macro-F1")
    ax_mod_f1.set_ylim(-0.02, 1.02)
    ax_mod_f1.grid(alpha=0.3)
    ax_mod_f1.legend(fontsize=8.5)

    fig.suptitle("Training & Validation Learning Curves", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_topic_eda(
    topic_comments_df: pd.DataFrame,
    topic_triplet_sentiments_df: pd.DataFrame,
    save_path: str | Path,
    dpi: int = 150,
) -> Path:
    """Create ONE combined two-panel Topic EDA figure with aligned topics & shared count scale.

    Panel A: Bar chart of collected comments per topic.
    Panel B: Stacked bar chart of annotated triplets per topic (Pos / Neg / Neu).
    """
    # Ensure identical topic ordering in both panels
    merged = pd.merge(
        topic_comments_df,
        topic_triplet_sentiments_df,
        on="topic",
        how="left",
    ).fillna(0)

    topics = merged["topic"].tolist()
    x = np.arange(len(topics))
    comment_counts = merged["comment_count"].to_numpy(dtype=float)
    pos_counts = merged["Pos"].to_numpy(dtype=float)
    neg_counts = merged["Neg"].to_numpy(dtype=float)
    neu_counts = merged["Neu"].to_numpy(dtype=float)
    triplet_totals = pos_counts + neg_counts + neu_counts

    shared_ymax = max(1.0, float(max(comment_counts.max(initial=0.0), triplet_totals.max(initial=0.0)))) * 1.10

    fig_width = max(15.0, min(26.0, 0.55 * len(topics) + 4.0))
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(fig_width, 6.5), sharey=True)

    # Panel A: comment counts per topic
    bars_a = ax_a.bar(x, comment_counts, color="#4c78a8", edgecolor="white", linewidth=0.5)
    ax_a.set_title("Panel A — Topic Distribution (Collected Comments)", fontsize=12.5, fontweight="bold")
    ax_a.set_xlabel("Topic", fontsize=10.5)
    ax_a.set_ylabel("Count (shared scale: comments in A, triplets in B)", fontsize=10.5)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(topics, rotation=55, ha="right", fontsize=8.5)
    ax_a.set_ylim(0, shared_ymax)
    ax_a.grid(axis="y", alpha=0.3)

    for bar, val in zip(bars_a, comment_counts):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + shared_ymax * 0.01,
            f"{int(val)}",
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=0,
        )

    # Panel B: stacked triplet sentiment counts per topic
    color_pos = "#2ca02c"
    color_neg = "#d62728"
    color_neu = "#7f7f7f"

    ax_b.bar(x, pos_counts, color=color_pos, label="Pos", edgecolor="white", linewidth=0.4)
    ax_b.bar(x, neg_counts, bottom=pos_counts, color=color_neg, label="Neg", edgecolor="white", linewidth=0.4)
    ax_b.bar(
        x,
        neu_counts,
        bottom=pos_counts + neg_counts,
        color=color_neu,
        label="Neu",
        edgecolor="white",
        linewidth=0.4,
    )
    ax_b.set_title("Panel B — Topic Sentiment Distribution (Annotated Triplets)", fontsize=12.5, fontweight="bold")
    ax_b.set_xlabel("Topic", fontsize=10.5)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(topics, rotation=55, ha="right", fontsize=8.5)
    ax_b.set_ylim(0, shared_ymax)
    ax_b.grid(axis="y", alpha=0.3)
    ax_b.legend(title="Sentiment", fontsize=9.5, title_fontsize=10)

    for xi, tot in zip(x, triplet_totals):
        ax_b.text(
            xi,
            tot + shared_ymax * 0.01,
            f"{int(tot)}",
            ha="center",
            va="bottom",
            fontsize=7,
        )

    fig.suptitle(
        "Topic & Sentiment EDA (Aligned Topic Order, Shared Count Axis)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out

"""Publication-quality figure generation (300 dpi, PDF + PNG).

Colorblind-safe palette (Okabe-Ito), serif fonts, minimal chartjunk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Okabe-Ito colorblind-safe palette
OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "legend.frameon": False,
    }
)


def _save(fig, path_no_ext: Path):
    fig.savefig(str(path_no_ext) + ".pdf", bbox_inches="tight")
    fig.savefig(str(path_no_ext) + ".png", bbox_inches="tight")
    plt.close(fig)


def fig1_scatter(scatter_csv: Path, out_dir: Path, r_value: float):
    df = pd.read_csv(scatter_csv)
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.scatter(df["T_true"], df["tau_est"], s=4, alpha=0.15, color=OI["blue"], linewidths=0, rasterized=True)
    x = np.linspace(0, 1, 100)
    ax.plot(x, x, color=OI["black"], lw=1.2, label="identity")
    ax.fill_between(x, x - 0.1, x + 0.1, color=OI["black"], alpha=0.08, label=r"$\pm 0.1$ band")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"Ground-truth latent trust $T_t$")
    ax.set_ylabel(r"Estimated trust $\tau_t$ (Proposed)")
    ax.set_title(f"Held-out recovery, r = {r_value:.3f}")
    ax.legend(loc="upper left")
    ax.set_aspect("equal")
    _save(fig, out_dir / "fig1_scatter")


def fig2_trajectories(persona_examples: Dict[str, dict], out_dir: Path):
    """persona_examples: {persona_name: {"T": arr, "estimators": {name: arr}}}"""
    personas = list(persona_examples.keys())
    n = len(personas)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.2), sharey=True)
    if n == 1:
        axes = [axes]
    colors = {"Proposed": OI["vermillion"], "Bayesian": OI["blue"], "HMM": OI["green"], "FixedThreshold": OI["orange"]}
    for ax, persona in zip(axes, personas):
        data = persona_examples[persona]
        steps = np.arange(len(data["T"]))
        ax.plot(steps, data["T"], color=OI["black"], lw=1.8, label="Ground truth $T_t$")
        for est_name, series in data["estimators"].items():
            ax.plot(steps, series, lw=1.2, color=colors.get(est_name, OI["purple"]), alpha=0.85, label=est_name)
        ax.set_title(persona.replace("_", " "), fontsize=9)
        ax.set_xlabel("Decision step")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("Trust")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        fontsize=8,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    _save(fig, out_dir / "fig2_trajectories")


def fig3_ablation_heatmap(grid_csv: Path, out_dir: Path):
    df = pd.read_csv(grid_csv)
    # Aggregate across weight triples for each beta to get the marginal,
    # and build a beta x weight-triple-index heatmap.
    df = df.copy()
    df["weight_label"] = df.apply(lambda r: f"({r.w_a:.2f},{r.w_d:.2f},{r.w_o:.2f})", axis=1)
    pivot = df.pivot(index="beta", columns="weight_label", values="MAE")

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    im = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{b:.1f}" for b in pivot.index])
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=60, ha="right", fontsize=6)
    ax.set_ylabel(r"$\beta$")
    ax.set_xlabel(r"$(w_a, w_d, w_o)$")
    ax.set_title("TRAIN MAE surface over smoothing / weight grid search")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("MAE (TRAIN)")

    # annotate the flat basin (min region within 5% of global min)
    min_val = pivot.values.min()
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            if pivot.values[i, j] <= min_val * 1.05:
                ax.text(j, i, "*", ha="center", va="center", color="white", fontsize=8)
    fig.tight_layout()
    _save(fig, out_dir / "fig3_ablation_heatmap")


def fig4_threshold_sensitivity(sens_csv: Path, out_dir: Path):
    """Event-level precision / recall / F1 vs. sustained ground-truth
    disengagement episodes (FIX 1), across the (theta_a, theta_d) grid.
    """
    df = pd.read_csv(sens_csv)
    prec_pivot = df.pivot(index="theta_a", columns="theta_d", values="precision")
    rec_pivot = df.pivot(index="theta_a", columns="theta_d", values="recall")
    f1_pivot = df.pivot(index="theta_a", columns="theta_d", values="f1")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    for ax, pivot, title in zip(axes, [prec_pivot, rec_pivot, f1_pivot], ["Precision", "Recall", "F1"]):
        im = ax.imshow(pivot.values, aspect="auto", cmap="magma", vmin=0, vmax=1)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"{v:.2f}" for v in pivot.index])
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{v:.2f}" for v in pivot.columns])
        ax.set_xlabel(r"$\theta_d$")
        ax.set_ylabel(r"$\theta_a$")
        ax.set_title(f"Event-level {title}\nvs. latent disengagement regime")
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    _save(fig, out_dir / "fig4_threshold_sensitivity")


def fig5_robustness(robustness_csv: Path, out_dir: Path):
    df = pd.read_csv(robustness_csv)
    mae_df = df[df["estimator"] != "ADAPTIVE_VS_FIXED_DELTA"].copy()
    delta_df = df[df["estimator"] == "ADAPTIVE_VS_FIXED_DELTA"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    colors = {"Proposed": OI["vermillion"], "Bayesian": OI["blue"], "HMM": OI["green"], "FixedThreshold": OI["orange"]}
    ax = axes[0]
    for est_name, sub in mae_df.groupby("estimator"):
        sub = sub.sort_values("oracle_accuracy")
        ax.plot(sub["oracle_accuracy"], sub["MAE"], marker="o", color=colors.get(est_name, OI["purple"]), label=est_name)
    ax.set_xlabel("Recommender (oracle) accuracy")
    ax.set_ylabel("MAE (held-out)")
    ax.set_title("Estimator MAE vs. recommender accuracy")
    ax.legend(fontsize=7)

    ax2 = axes[1]
    delta_df = delta_df.sort_values("oracle_accuracy")
    ax2.plot(delta_df["oracle_accuracy"], delta_df["accuracy_delta"], marker="s", color=OI["black"])
    ax2.axhline(0, color=OI["black"], lw=0.6, linestyle="--")
    ax2.set_xlabel("Recommender (oracle) accuracy")
    ax2.set_ylabel("Adaptive - Fixed task accuracy")
    ax2.set_title("Adaptive-vs-fixed accuracy delta")
    fig.tight_layout()
    _save(fig, out_dir / "fig5_robustness")

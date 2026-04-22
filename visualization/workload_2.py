"""
Workload 2 – Quantization Benchmark Plots
==========================================
1. Throughput bar chart with CI error bars
2. Latency percentile grouped bar chart (mean, p50, p95, p99)
3. Accuracy vs. Throughput scatter (tradeoff plot)
"""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid", palette="deep")
OUTDIR = "visualization/workload_2"
os.makedirs(OUTDIR, exist_ok=True)

QUANT_METHODS = ["FP16", "INT8", "INT4"]
COLORS = {"FP16": "C0", "INT8": "C1", "INT4": "C2"}
BAR_COLORS = [COLORS[q] for q in QUANT_METHODS]


def _ci95(arr: np.ndarray) -> float:
    if len(arr) < 2:
        return 0.0
    se = stats.sem(arr)
    return float(se * stats.t.ppf(0.975, df=len(arr) - 1))


def load(json_path: str) -> dict[str, dict[str, dict]]:
    with open(json_path) as f:
        raw = json.load(f)
    summary = {}
    for method, runs in raw.items():
        metrics: dict[str, list[float]] = {}
        for run in runs:
            for key, val in run.items():
                if isinstance(val, list):
                    if not val:
                        continue
                    val = float(np.mean(val))
                metrics.setdefault(key, []).append(float(val))
        summary[method] = {
            mk: {"mean": float(np.mean(v)), "ci95": _ci95(np.array(v)), "values": v}
            for mk, v in metrics.items()
        }
    return summary


# ── 1. Throughput Bar Chart ───────────────────────────────────────────────────
def plot_throughput(summary: dict):
    means = [summary[q]["throughput"]["mean"] for q in QUANT_METHODS]
    cis   = [summary[q]["throughput"]["ci95"]  for q in QUANT_METHODS]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = np.arange(len(QUANT_METHODS))
    bars = ax.bar(x, means, yerr=cis, color=BAR_COLORS, width=0.5,
                  error_kw=dict(elinewidth=1.5, capsize=5, capthick=1.5),
                  zorder=3)

    # Annotate bar tops
    for bar, mean, ci in zip(bars, means, cis):
        ax.text(bar.get_x() + bar.get_width() / 2,
                mean + ci + 40,
                f"{mean:,.0f}", ha="center", va="bottom", fontsize=9)

    # Baseline reference line at FP16
    fp16_mean = means[0]
    ax.axhline(fp16_mean, color="gray", linewidth=1, linestyle=":",
               alpha=0.7, label=f"FP16 baseline ({fp16_mean:,.0f} tok/s)")

    ax.set_xticks(x)
    ax.set_xticklabels(QUANT_METHODS)
    ax.set_ylabel("Throughput (tokens/s)")
    ax.set_xlabel("Quantization method")
    ax.set_title("Throughput by Quantization Method\n(1000 concurrent prompts, 95% CI)")
    ax.legend(fontsize=9)
    ax.set_ylim(0, max(means) * 1.15)
    fig.tight_layout()
    out = os.path.join(OUTDIR, "1_throughput_by_quantization.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


# ── 2. Latency Percentile Grouped Bar Chart ───────────────────────────────────
def plot_latency_percentiles(summary: dict):
    metrics   = ["latency_mean", "latency_p50", "latency_p95", "latency_p99"]
    labels    = ["Mean", "p50", "p95", "p99"]
    n_metrics = len(metrics)
    n_methods = len(QUANT_METHODS)

    group_width = 0.7
    bar_width   = group_width / n_methods
    x           = np.arange(n_metrics)

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, (method, color) in enumerate(zip(QUANT_METHODS, BAR_COLORS)):
        offsets = x - group_width / 2 + bar_width * (i + 0.5)
        means   = [summary[method][m]["mean"] for m in metrics]
        cis     = [summary[method][m]["ci95"]  for m in metrics]
        ax.bar(offsets, means, width=bar_width, color=color, label=method,
               yerr=cis, error_kw=dict(elinewidth=1.2, capsize=3, capthick=1.2),
               zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Latency (s)")
    ax.set_xlabel("Latency percentile")
    ax.set_title("Latency Percentiles by Quantization Method\n(1000 concurrent prompts, 95% CI)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(OUTDIR, "2_latency_percentiles_by_quantization.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


# ── 3. Accuracy vs. Throughput Scatter ───────────────────────────────────────
def plot_accuracy_vs_throughput(summary: dict):
    fig, ax = plt.subplots(figsize=(6, 4.5))

    for method, color in zip(QUANT_METHODS, BAR_COLORS):
        tput_vals = summary[method]["throughput"]["values"]
        acc_vals  = summary[method]["accuracy"]["values"]

        tput_mean = summary[method]["throughput"]["mean"]
        tput_ci   = summary[method]["throughput"]["ci95"]
        acc_mean  = summary[method]["accuracy"]["mean"]
        acc_ci    = summary[method]["accuracy"]["ci95"]

        # Individual run points (small, semi-transparent)
        ax.scatter(tput_vals, acc_vals, color=color, alpha=0.35, s=30, zorder=3)

        # Mean point (large)
        ax.scatter(tput_mean, acc_mean, color=color, s=120, zorder=5,
                   edgecolors="white", linewidths=1.2)

        # CI cross-hairs on mean
        ax.errorbar(tput_mean, acc_mean,
                    xerr=tput_ci, yerr=acc_ci,
                    fmt="none", color=color,
                    elinewidth=1.5, capsize=4, capthick=1.5, zorder=4)

        # Label
        ax.annotate(method, (tput_mean, acc_mean),
                    textcoords="offset points", xytext=(8, 6), fontsize=10,
                    color=color, fontweight="bold")

    ax.set_xlabel("Throughput (tokens/s)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs. Throughput Tradeoff\nby Quantization Method (95% CI)")

    # Diagonal guide: "ideal" direction annotation
    ax.annotate("", xy=(0.97, 0.97), xycoords="axes fraction",
                xytext=(0.80, 0.80),
                arrowprops=dict(arrowstyle="->", color="gray", lw=1.2))
    ax.text(0.78, 0.78, "ideal", transform=ax.transAxes,
            fontsize=8, color="gray", ha="right", va="top")

    fig.tight_layout()
    out = os.path.join(OUTDIR, "3_accuracy_vs_throughput.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    summary = load("visualization/workload_2.json")
    plot_throughput(summary)
    plot_latency_percentiles(summary)
    plot_accuracy_vs_throughput(summary)
    print("\nAll plots saved to", OUTDIR)
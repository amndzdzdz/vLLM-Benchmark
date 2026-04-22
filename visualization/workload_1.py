"""
Scalability Benchmark Plots – CPU vs GPU (combined figures)
============================================================
Produces three figures, each with two rows (CPU top, GPU bottom):
  1. Throughput vs. Concurrent Users
  2. Latency Percentiles vs. Concurrent Users
  3. Throughput Efficiency Curve
"""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid", palette="deep")
OUTDIR = "visualization/workload_1"
os.makedirs(OUTDIR, exist_ok=True)

GPU_CONCURRENCIES = [1, 8, 16, 32]
CPU_CONCURRENCIES = [1, 8, 16]

COLORS = {
    "throughput":  "C0",
    "latency_mean": "C0",
    "latency_p50": "C1",
    "latency_p95": "C2",
    "latency_p99": "C3",
    "efficiency":  "C4",
    "ttft_mean": "C0",
    "ttft_p50":  "C1",
    "ttft_p95":  "C2",
    "ttft_p99":  "C3",
}


def _ci95(arr: np.ndarray) -> float:
    if len(arr) < 2:
        return 0.0
    se = stats.sem(arr)
    return float(se * stats.t.ppf(0.975, df=len(arr) - 1))


def load(json_path: str) -> dict[int, dict[str, dict]]:
    with open(json_path) as f:
        raw = json.load(f)
    summary = {}
    for k, runs in raw.items():
        n = int(k)
        metrics: dict[str, list[float]] = {}
        for run in runs:
            for key, val in run.items():
                if isinstance(val, list):
                    if len(val) == 0:
                        continue
                    val = float(np.mean(val))
                metrics.setdefault(key, []).append(float(val))
        summary[n] = {
            mk: {"mean": float(np.mean(v)), "ci95": _ci95(np.array(v)), "values": v}
            for mk, v in metrics.items()
        }
    return summary


def _means_cis(summary, metric, concurrencies):
    means = [summary[n][metric]["mean"] for n in concurrencies]
    cis   = [summary[n][metric]["ci95"]  for n in concurrencies]
    return np.array(means), np.array(cis)


def _add_errorbar(ax, xs, means, cis, fmt, color, label):
    ax.errorbar(
        xs, means, yerr=cis,
        fmt=fmt, color=color,
        elinewidth=1.5, capsize=4, capthick=1.5,
        markersize=8, linewidth=1.8, label=label,
    )


# ── 1. Throughput ─────────────────────────────────────────────────────────────
def plot_throughput(cpu_sum, gpu_sum):
    fig, (ax_cpu, ax_gpu) = plt.subplots(2, 1, figsize=(7, 8), sharex=False)

    for ax, summary, concurrencies, title in [
        (ax_cpu, cpu_sum, CPU_CONCURRENCIES, "CPU"),
        (ax_gpu, gpu_sum, GPU_CONCURRENCIES, "GPU"),
    ]:
        means, cis = _means_cis(summary, "throughput", concurrencies)
        _add_errorbar(ax, concurrencies, means, cis, "o-", COLORS["throughput"], "Throughput")
        for x, y in zip(concurrencies, means):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                        xytext=(6, 6), fontsize=9)
        ax.set_ylabel("Throughput (tokens/s)")
        ax.set_title(title)
        ax.set_xticks(concurrencies)
        ax.legend(fontsize=9)

    ax_cpu.set_xlabel("")
    ax_gpu.set_xlabel("Concurrent users")
    fig.suptitle("Throughput vs. Concurrent Users", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "1_throughput_vs_users.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved: 1_throughput_vs_users.pdf")


# ── 2. Latency Percentiles ────────────────────────────────────────────────────
def plot_latency_percentiles(cpu_sum, gpu_sum):
    fig, (ax_cpu, ax_gpu) = plt.subplots(2, 1, figsize=(7, 8), sharex=False)

    configs = [
        ("latency_mean", "mean",  "o-",  COLORS["latency_mean"]),
        ("latency_p50",  "p50",   "s--", COLORS["latency_p50"]),
        ("latency_p95",  "p95",   "^--", COLORS["latency_p95"]),
        ("latency_p99",  "p99",   "D--", COLORS["latency_p99"]),
    ]

    for ax, summary, concurrencies, title in [
        (ax_cpu, cpu_sum, CPU_CONCURRENCIES, "CPU"),
        (ax_gpu, gpu_sum, GPU_CONCURRENCIES, "GPU"),
    ]:
        for metric, label, fmt, color in configs:
            means, cis = _means_cis(summary, metric, concurrencies)
            _add_errorbar(ax, concurrencies, means, cis, fmt, color, label)
        ax.set_ylabel("Latency (s)")
        ax.set_title(title)
        ax.set_xticks(concurrencies)
        ax.legend(fontsize=9)

    ax_cpu.set_xlabel("")
    ax_gpu.set_xlabel("Concurrent users")
    fig.suptitle("Latency Percentiles vs. Concurrent Users", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "2_latency_percentiles.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved: 2_latency_percentiles.pdf")


# ── 3. Throughput Efficiency ──────────────────────────────────────────────────
def plot_efficiency(cpu_sum, gpu_sum):
    fig, (ax_cpu, ax_gpu) = plt.subplots(2, 1, figsize=(7, 8), sharex=False)

    for ax, summary, concurrencies, title in [
        (ax_cpu, cpu_sum, CPU_CONCURRENCIES, "CPU"),
        (ax_gpu, gpu_sum, GPU_CONCURRENCIES, "GPU"),
    ]:
        tput_means, tput_cis = _means_cis(summary, "throughput", concurrencies)
        n = np.array(concurrencies)
        eff_means = tput_means / n
        eff_cis   = tput_cis   / n
        _add_errorbar(ax, concurrencies, eff_means, eff_cis,
                      "o-", COLORS["efficiency"], "Throughput per user")
        for x, y in zip(concurrencies, eff_means):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                        xytext=(6, 6), fontsize=9)
        baseline = eff_means[0]
        ax.axhline(baseline, color="gray", linewidth=1, linestyle=":",
                   alpha=0.7, label=f"Ideal baseline ({baseline:.2f} tok/s/user)")
        ax.set_ylabel("Throughput per user (tokens/s/user)")
        ax.set_title(title)
        ax.set_xticks(concurrencies)
        ax.legend(fontsize=9)

    ax_cpu.set_xlabel("")
    ax_gpu.set_xlabel("Concurrent users")
    fig.suptitle("Throughput Efficiency vs. Concurrent Users", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "3_throughput_efficiency.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved: 3_throughput_efficiency.pdf")


def plot_ttft(cpu_sum, gpu_sum):
    fig, (ax_cpu, ax_gpu) = plt.subplots(2, 1, figsize=(7, 8), sharex=False)

    configs = [
        ("ttft_mean", "mean",  "o-",  COLORS["ttft_mean"]),
        ("ttft_p50",  "p50",   "s--", COLORS["ttft_p50"]),
        ("ttft_p95",  "p95",   "^--", COLORS["ttft_p95"]),
        ("ttft_p99",  "p99",   "D--", COLORS["ttft_p99"]),
    ]

    for ax, summary, concurrencies, title, unit in [
        (ax_cpu, cpu_sum, CPU_CONCURRENCIES, "CPU", "s"),
        (ax_gpu, gpu_sum, GPU_CONCURRENCIES, "GPU", "s"),
    ]:
        for metric, label, fmt, color in configs:
            means, cis = _means_cis(summary, metric, concurrencies)
            _add_errorbar(ax, concurrencies, means, cis, fmt, color, label)

        ax.set_ylabel(f"TTFT ({unit})")
        ax.set_title(title)
        ax.set_xticks(concurrencies)
        ax.legend(fontsize=9)

    ax_cpu.set_xlabel("")
    ax_gpu.set_xlabel("Concurrent users")

    fig.suptitle("Time to First Token (TTFT) vs. Concurrent Users", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = os.path.join(OUTDIR, "4_ttft_vs_users.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    cpu_sum = load("visualization/workload_1_cpu.json")
    gpu_sum = load("visualization/workload_1_gpu.json")

    plot_throughput(cpu_sum, gpu_sum)
    plot_latency_percentiles(cpu_sum, gpu_sum)
    plot_efficiency(cpu_sum, gpu_sum)
    plot_ttft(cpu_sum, gpu_sum)
    print("\nAll plots saved to", OUTDIR)

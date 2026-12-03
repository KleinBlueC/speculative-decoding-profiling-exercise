#!/usr/bin/env python3
"""Create Ngram-specific figures from analyze_expansion_v3.py outputs."""
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/sd_algorithm_sweep/results/unified_30prompt_matrix/benchmark/ngram").resolve()
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DS = ("instructcoder", "sharegpt")
BS = (1, 2, 4, 6, 8)
KS = (1, 2, 4, 6, 8)
STAGES = (("Drafting", "drafting_step_share_pct_mean", "drafting_step_ms_mean", "#2E75B6"),
          ("Verification", "verification_step_share_pct_mean", "verification_step_ms_mean", "#F28E2B"),
          ("Sampling / rejection", "sampling_step_share_pct_mean", "sampling_step_ms_mean", "#59A14F"),
          ("Other", "other_step_share_pct_mean", "other_step_ms_mean", "#E15759"))
COLORS = dict(zip(KS, ("#F28E2B", "#E15759", "#59A14F", "#B07AA1", "#76B7B2")))

def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def val(row, key):
    v = row.get(key, "")
    return float(v) if v not in ("", "None", None) else math.nan

cells = {(r["dataset"], int(r["concurrency"]), r["method"], int(r["k"])): r
         for r in read("cell_summary.csv")}
runs = defaultdict(list)
for r in read("run_summary.csv"):
    runs[(r["dataset"], int(r["concurrency"]), r["method"], int(r["k"]))].append(r)

# Throughput and paired speedup over concurrency.
for metric, ylabel, filename in (("tokens_per_second_mean", "Output throughput (tokens/s)", "ngram_throughput_vs_concurrency.png"),
                                  ("throughput_speedup_vs_ar", "Throughput speedup vs paired AR", "ngram_speedup_vs_concurrency.png")):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    for ax, ds in zip(axes, DS):
        for k in KS:
            rr = [cells[(ds, b, f"Ngram k{k}", k)] for b in BS]
            ax.plot(BS, [val(r, metric) for r in rr], marker="o", color=COLORS[k], label=f"k={k}")
        if metric == "tokens_per_second_mean":
            ar = [cells[(ds, b, "AR", 0)] for b in BS]
            ax.plot(BS, [val(r, metric) for r in ar], marker="s", color="#333333", label="AR")
        else:
            ax.axhline(1, color="#333333", linewidth=1, linestyle="--")
        ax.set(title=ds.title(), xlabel="Concurrency", ylabel=ylabel)
        ax.set_xticks(BS, [f"B{b}" for b in BS]); ax.grid(alpha=.25)
    axes[0].legend(ncol=3, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / filename, dpi=180); plt.close(fig)

# k sweep by concurrency.
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, ds in zip(axes, DS):
    for b in BS:
        ax.plot(KS, [val(cells[(ds, b, f"Ngram k{k}", k)], "throughput_speedup_vs_ar") for k in KS],
                marker="o", label=f"B{b}")
    ax.axhline(1, color="#333333", linewidth=1, linestyle="--")
    ax.set(title=ds.title(), xlabel="Ngram draft length k", ylabel="Throughput speedup vs AR")
    ax.set_xticks(KS); ax.grid(alpha=.25)
axes[0].legend(ncol=2, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "ngram_speedup_vs_k.png", dpi=180); plt.close(fig)

# Mean per-step phase proportions at fixed concurrency.
for ds in DS:
    for b in BS:
        labels = ["AR"] + [f"Ngram k{k}" for k in KS]
        bottom = [0.] * len(labels)
        fig, ax = plt.subplots(figsize=(10, 5))
        for stage, share, _, color in STAGES:
            vals = [val(cells[(ds, b, label, 0 if label == "AR" else int(label.split("k")[-1]))], share)
                    for label in labels]
            ax.barh(labels, vals, left=bottom, color=color, edgecolor="white", label=stage)
            bottom = [x+y for x, y in zip(bottom, vals)]
        ax.set(xlim=(0, 100), xlabel="Mean per-step wall-time share (%)",
               title=f"{ds.title()} · B{b} stage decomposition")
        ax.legend(ncol=4, fontsize=8); ax.grid(axis="x", alpha=.2)
        fig.tight_layout(); fig.savefig(FIG / f"ngram_time_share_{ds}_b{b}.png", dpi=180); plt.close(fig)

# Acceptance by proposed position.
acc = defaultdict(list)
for r in read("acceptance_by_position.csv"):
    if r["method"].startswith("Ngram"):
        acc[(r["dataset"], int(r["concurrency"]), int(r["method"].split("k")[-1]), int(r["position"]))].append(int(r["accepted"]))
for ds in DS:
    fig, ax = plt.subplots(figsize=(8, 5))
    for k in KS:
        positions = sorted({p for d, _, kk, p in acc if d == ds and kk == k})
        if not positions: continue
        y = [100 * statistics.mean(v for (d, _, kk, pp), values in acc.items()
                                   if d == ds and kk == k and pp == p for v in values) for p in positions]
        ax.plot(positions, y, marker="o", label=f"k={k}", color=COLORS[k])
    ax.set(title=f"{ds.title()} · Ngram acceptance by draft position", xlabel="Draft position", ylabel="Accepted proposals (%)")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(FIG / f"ngram_acceptance_{ds}.png", dpi=180); plt.close(fig)

print(f"Generated Ngram figures in {FIG}")

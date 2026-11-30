from __future__ import annotations
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results").resolve()
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
DATASETS = ("instructcoder", "sharegpt")
BATCHES = (1, 2, 4, 6, 8)
KS = (1, 2, 4, 6, 8)
METHODS = [("AR", "AR", 0)] + [(f"EAGLE3 k{k}", "EAGLE3", k) for k in KS]
STAGES = [
    ("Drafting", "drafting_step_share_pct_mean", "drafting_step_ms_mean", "#2E75B6"),
    ("Target verification", "verification_step_share_pct_mean", "verification_step_ms_mean", "#F28E2B"),
    ("Sampling / rejection", "sampling_step_share_pct_mean", "sampling_step_ms_mean", "#59A14F"),
    ("Other", "other_step_share_pct_mean", "other_step_ms_mean", "#E15759"),
]
METHOD_COLORS = {"AR": "#4E79A7"}
for k, color in zip(KS, ("#F28E2B", "#E15759", "#59A14F", "#B07AA1", "#76B7B2")):
    METHOD_COLORS[f"EAGLE3 k{k}"] = color
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 12, "axes.labelsize": 10,
    "legend.fontsize": 8, "figure.dpi": 150,
    "savefig.dpi": 180, "axes.spines.top": False,
    "axes.spines.right": False,
})

def read_csv(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def fnum(row, key):
    value = row.get(key, "")
    return float(value) if value not in (None, "", "None") else math.nan

cells = {}
for r in read_csv("cell_summary.csv"):
    key = (r["dataset"], int(r["concurrency"]), r["method"], int(r["k"]))
    cells[key] = r

runs = defaultdict(list)
for r in read_csv("run_summary.csv"):
    key = (r["dataset"], int(r["concurrency"]), r["method"], int(r["k"]))
    runs[key].append(r)

# Paired per-repeat speedup ratios use the same repeat and source IDs.
ratio_values = {}
for ds in DATASETS:
    for b in BATCHES:
        ar = {int(r["repeat"]): r for r in runs[(ds, b, "AR", 0)]}
        for k in KS:
            sd = {int(r["repeat"]): r for r in runs[(ds, b, f"EAGLE3 k{k}", k)]}
            tput = []
            latency = []
            for rep in sorted(ar.keys() & sd.keys()):
                a, s = ar[rep], sd[rep]
                if a["source_ids"] != s["source_ids"]:
                    raise ValueError(f"Prompt pairing mismatch: {ds} B{b} k{k} r{rep}")
                tput.append(float(s["tokens_per_second"]) / float(a["tokens_per_second"]))
                latency.append(float(a["e2e_ms"]) / float(s["e2e_ms"]))
            ratio_values[(ds, b, k)] = (statistics.mean(tput), statistics.stdev(tput),
                                         statistics.mean(latency), statistics.stdev(latency))

# Time-share bars, one fixed concurrency per image.
for ds in DATASETS:
    for b in BATCHES:
        labels = [m[0] for m in METHODS]
        fig, ax = plt.subplots(figsize=(10.5, 4.9))
        left = [0.0] * len(labels)
        for stage_name, share_key, _, color in STAGES:
            values = [fnum(cells[(ds, b, label, k)], share_key) for label, _, k in METHODS]
            ax.barh(labels, values, left=left, color=color, edgecolor="white", linewidth=0.6,
                    label=stage_name, height=0.68)
            for i, (v, l) in enumerate(zip(values, left)):
                if v >= 8:
                    color_text = "white" if stage_name in ("Drafting", "Sampling / rejection") else "#222222"
                    ax.text(l + v / 2, i, f"{v:.0f}%", ha="center", va="center", color=color_text,
                            fontsize=8, fontweight="bold")
            left = [x + y for x, y in zip(left, values)]
        ax.set_xlim(0, 100)
        ax.set_xlabel("Mean per-step wall-time share (%)")
        ax.set_title(f"{ds.title()} - time decomposition at B{b}")
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        fig.savefig(FIG / f"time_share_concurrency_{ds}_b{b}.png", bbox_inches="tight")
        plt.close(fig)

# Time-share bars, one fixed k per image; each concurrency has AR and EAGLE3-k bars.
for ds in DATASETS:
    for k in KS:
        fig, ax = plt.subplots(figsize=(11.2, 5.2))
        x = list(range(len(BATCHES)))
        width = 0.34
        bar_specs = [("AR", 0, -width / 2), (f"EAGLE3 k{k}", k, width / 2)]
        for method, mk, shift in bar_specs:
            bottom = [0.0] * len(BATCHES)
            for stage_name, share_key, _, color in STAGES:
                vals = [fnum(cells[(ds, b, method, mk)], share_key) for b in BATCHES]
                bars = ax.bar([q + shift for q in x], vals, width, bottom=bottom,
                              color=color, edgecolor="white", linewidth=0.45,
                              label=stage_name if method == "AR" else None)
                for i, (v, base) in enumerate(zip(vals, bottom)):
                    if v >= 12:
                        txt = "white" if stage_name in ("Drafting", "Sampling / rejection") else "#222222"
                        ax.text(x[i] + shift, base + v / 2, f"{v:.0f}", ha="center", va="center",
                                color=txt, fontsize=7, fontweight="bold")
                bottom = [a + bval for a, bval in zip(bottom, vals)]
        ax.set_xticks(x, [f"B{b}" for b in BATCHES])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Mean per-step wall-time share (%)")
        ax.set_title(f"{ds.title()} - AR vs EAGLE3 k{k} across concurrency")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
        ax.text(0.5, -0.29, "Each B has paired bars: AR (left) and EAGLE3 (right). Colors: draft / verify / sample / other.",
                transform=ax.transAxes, ha="center", va="top", fontsize=8, color="#555555")
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        fig.savefig(FIG / f"time_share_k_{ds}_k{k}.png", bbox_inches="tight")
        plt.close(fig)

# Absolute per-step stage milliseconds. Average steps within each run, then average runs.
step_rows = read_csv("per_step_timing.csv")
run_stage = defaultdict(lambda: defaultdict(list))
for r in step_rows:
    key = (r["dataset"], int(r["concurrency"]), r["method"], int(r["k"]), int(r["repeat"]))
    for stage, col in (("drafting", "drafting_ms"), ("verification", "verification_ms"),
                        ("sampling", "sampling_ms"), ("other", "other_ms")):
        run_stage[key][stage].append(float(r[col]))
stage_means = defaultdict(lambda: defaultdict(list))
for key, phases in run_stage.items():
    ds, b, method, k, repeat = key
    for stage, values in phases.items():
        stage_means[(ds, b, method, k)][stage].append(statistics.mean(values))
for ds in DATASETS:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4), sharex=True)
    for ax, (stage_name, share_key, ms_key, color) in zip(axes.flat, STAGES):
        stage = {"Drafting":"drafting", "Target verification":"verification",
                 "Sampling / rejection":"sampling", "Other":"other"}[stage_name]
        for label, _, k in METHODS:
            y = [statistics.mean(stage_means[(ds, b, label, k)][stage]) for b in BATCHES]
            ax.plot(BATCHES, y, marker="o", linewidth=1.8, markersize=4,
                    color=METHOD_COLORS[label], label=label)
        ax.set_title(stage_name)
        ax.set_xticks(BATCHES, [f"B{b}" for b in BATCHES])
        ax.set_ylabel("Milliseconds / scheduler step")
        ax.grid(alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.015), frameon=False)
    fig.suptitle(f"{ds.title()} - absolute per-step phase time", y=0.99, fontsize=14)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(FIG / f"stage_time_concurrency_{ds}.png", bbox_inches="tight")
    plt.close(fig)
# End-to-end throughput and latency against concurrency, with repeat standard deviations.
for metric, sd_metric, ylabel, filename, title in [
    ("tokens_per_second_mean", "tokens_per_second_sd", "Output throughput (tokens/s)", "e2e_throughput_vs_concurrency.png", "End-to-end throughput vs concurrency"),
    ("e2e_ms_mean", "e2e_ms_sd", "Generation latency (ms)", "e2e_latency_vs_concurrency.png", "End-to-end generation latency vs concurrency"),
]:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), sharex=True)
    for ax, ds in zip(axes, DATASETS):
        for label, _, k in METHODS:
            y = [fnum(cells[(ds, b, label, k)], metric) for b in BATCHES]
            err = [fnum(cells[(ds, b, label, k)], sd_metric) for b in BATCHES]
            ax.errorbar(BATCHES, y, yerr=err, marker="o", capsize=2, linewidth=1.7,
                        markersize=4, color=METHOD_COLORS[label], label=label)
        ax.set_title(ds.title())
        ax.set_xticks(BATCHES, [f"B{b}" for b in BATCHES])
        ax.set_xlabel("Concurrency")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.04), frameon=False)
    fig.suptitle(title + " (mean +/- 1 SD, n=5)", y=1.12, fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG / filename, bbox_inches="tight")
    plt.close(fig)

# Paired throughput and latency speedup vs AR, by concurrency.
for metric_index, filename, title, ylabel in [
    (0, "e2e_speedup_vs_ar.png", "Paired throughput speedup vs AR", "Throughput speedup (x)"),
    (2, "latency_speedup_vs_ar.png", "Paired latency speedup vs AR", "Latency speedup (x)"),
]:
    sd_index = metric_index + 1
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), sharex=True, sharey=True)
    for ax, ds in zip(axes, DATASETS):
        for k in KS:
            vals = [ratio_values[(ds, b, k)] for b in BATCHES]
            y = [v[metric_index] for v in vals]
            err = [v[sd_index] for v in vals]
            ax.errorbar(BATCHES, y, yerr=err, marker="o", capsize=2, linewidth=1.8,
                        markersize=4, color=METHOD_COLORS[f"EAGLE3 k{k}"], label=f"k={k}")
        ax.axhline(1.0, color="#555555", linewidth=1, linestyle="--", label="AR parity")
        ax.set_title(ds.title())
        ax.set_xticks(BATCHES, [f"B{b}" for b in BATCHES])
        ax.set_xlabel("Concurrency")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.04), frameon=False)
    fig.suptitle(title + " (paired by prompt and repeat, mean +/- 1 SD)", y=1.12, fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG / filename, bbox_inches="tight")
    plt.close(fig)

# EAGLE3 draft-width sweeps, separate dataset images.
for ds in DATASETS:
    for metric, sd_metric, ylabel, prefix, title in [
        ("tokens_per_second_mean", "tokens_per_second_sd", "Output throughput (tokens/s)", "eagle3_throughput_vs_k", "EAGLE3 throughput vs draft length"),
    ]:
        fig, ax = plt.subplots(figsize=(8.4, 5.2))
        for b in BATCHES:
            y = [fnum(cells[(ds, b, f"EAGLE3 k{k}", k)], metric) for k in KS]
            err = [fnum(cells[(ds, b, f"EAGLE3 k{k}", k)], sd_metric) for k in KS]
            ax.errorbar(KS, y, yerr=err, marker="o", capsize=2, linewidth=1.8,
                        markersize=4, label=f"B{b}")
        ax.set_xticks(KS, [f"k={k}" for k in KS])
        ax.set_xlabel("Draft length k")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ds.title()} - {title}")
        ax.grid(alpha=0.25)
        ax.legend(ncol=5, frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / f"{prefix}_{ds}.png", bbox_inches="tight")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for b in BATCHES:
        vals = [ratio_values[(ds, b, k)] for k in KS]
        ax.errorbar(KS, [x[0] for x in vals], yerr=[x[1] for x in vals], marker="o",
                    capsize=2, linewidth=1.8, markersize=4, label=f"B{b}")
    ax.axhline(1.0, color="#555555", linewidth=1, linestyle="--", label="AR parity")
    ax.set_xticks(KS, [f"k={k}" for k in KS])
    ax.set_xlabel("Draft length k")
    ax.set_ylabel("Paired throughput speedup vs AR (x)")
    ax.set_title(f"{ds.title()} - EAGLE3 speedup vs draft length")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / f"eagle3_speedup_vs_k_{ds}.png", bbox_inches="tight")
    plt.close(fig)

# Runtime model memory: loaded weights and startup consumed memory.
fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
for ax, ds in zip(axes, DATASETS):
    labels = [m[0] for m in METHODS]
    weights, consumed = [], []
    for label, _, k in METHODS:
        rows = [cells[(ds, b, label, k)] for b in BATCHES]
        weights.append(statistics.mean(fnum(r, "loaded_weights_gib") for r in rows))
        consumed.append(statistics.mean(fnum(r, "consumed_gib") for r in rows))
    y = list(range(len(labels)))
    h = 0.34
    ax.barh([i-h/2 for i in y], weights, h, color="#4E79A7", label="Loaded model weights")
    ax.barh([i+h/2 for i in y], consumed, h, color="#F28E2B", label="Startup consumed")
    for i, (w, c) in enumerate(zip(weights, consumed)):
        ax.text(max(w,c)+0.04, i, f"{w:.2f}/{c:.2f}", va="center", fontsize=8)
    ax.set_yticks(y, labels)
    ax.set_xlabel("GiB")
    ax.set_title(ds.title())
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.03), frameon=False)
fig.suptitle("Static model weights and startup memory", y=1.11, fontsize=14)
fig.tight_layout()
fig.savefig(FIG / "static_memory_by_method.png", bbox_inches="tight")
plt.close(fig)

# Runtime KV capacity and allocator budget. Values are printed in every cell.
for ds in DATASETS:
    row_methods = [("AR", 0)] + [(f"EAGLE3 k{k}", k) for k in KS]
    cap = [[fnum(cells[(ds, b, label, k)], "kv_capacity_tokens") for b in BATCHES] for label, k in row_methods]
    budget = [[fnum(cells[(ds, b, label, k)], "kv_budget_gib") for b in BATCHES] for label, k in row_methods]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.6))
    images = []
    for ax, data, title, fmt, norm in [
        (axes[0], cap, "vLLM KV capacity (tokens)", lambda v: f"{v/1000:.1f}k", LogNorm(vmin=500, vmax=10000)),
        (axes[1], budget, "Available KV budget (GiB)", lambda v: f"{v:.2f}", None),
    ]:
        im = ax.imshow(data, aspect="auto", cmap="viridis", norm=norm)
        images.append(im)
        ax.set_xticks(range(len(BATCHES)), [f"B{b}" for b in BATCHES])
        ax.set_yticks(range(len(row_methods)), [r[0] for r in row_methods])
        ax.set_title(title)
        for i, row in enumerate(data):
            for j, v in enumerate(row):
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=8,
                        color="white" if v < (3000 if title.startswith("vLLM") else 0.65) else "black")
    fig.colorbar(images[0], ax=axes[0], fraction=0.046, pad=0.04, label="tokens (log color scale)")
    fig.colorbar(images[1], ax=axes[1], fraction=0.046, pad=0.04, label="GiB")
    fig.suptitle(f"{ds.title()} - runtime KV headroom across the matrix", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG / f"runtime_kv_memory_{ds}.png", bbox_inches="tight")
    plt.close(fig)

# Theoretical per-token KV cost from the same Qwen3-8B AWQ model manifest.
mem = json.loads((Path(__file__).resolve().parents[2] / "inputs/kv_model.json").read_text(encoding="utf-8"))
ar_kib = float(mem.get("target_kv_per_token_kib", 144))
eagle_kib = float(mem.get("eagle3_total_kv_per_token_kib", 148))
fig, ax = plt.subplots(figsize=(7.2, 4.1))
labels = ["AR target KV", "EAGLE3 target + draft KV"]
vals = [ar_kib, eagle_kib]
colors = ["#4E79A7", "#E15759"]
bars = ax.bar(labels, vals, color=colors, width=0.55)
for bar, val in zip(bars, vals):
    ax.text(bar.get_x()+bar.get_width()/2, val+1.5, f"{val:.0f} KiB/token", ha="center", fontweight="bold")
ax.set_ylabel("Theoretical KV allocation per generated token (KiB)")
ax.set_ylim(0, max(vals)*1.22)
ax.set_title("Model-spec per-token KV cost (not runtime capacity)")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(FIG / "kv_per_token_cost.png", bbox_inches="tight")
plt.close(fig)

# EAGLE3 acceptance by draft position, pooled over B and repeats.
accept_rows = read_csv("acceptance_by_position.csv")
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
for ax, ds in zip(axes, DATASETS):
    by = defaultdict(list)
    for r in accept_rows:
        if r["dataset"] == ds and r["method"].startswith("EAGLE3"):
            k = int(r["method"].split("k")[-1])
            by[(k, int(r["position"]))].append(int(r["accepted"]))
    for k in KS:
        positions = sorted(p for kk, p in by if kk == k)
        if positions:
            y = [statistics.mean(by[(k,p)]) for p in positions]
            ax.plot(positions, y, marker="o", linewidth=1.6, markersize=3.5,
                    color=METHOD_COLORS[f"EAGLE3 k{k}"], label=f"k={k}")
    ax.set_title(ds.title())
    ax.set_xlabel("Draft token position")
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Acceptance probability")
    ax.grid(alpha=0.25)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.03), frameon=False)
fig.suptitle("EAGLE3 acceptance by draft position (pooled over concurrency and repeats)", y=1.11, fontsize=14)
fig.tight_layout()
fig.savefig(FIG / "acceptance_by_position.png", bbox_inches="tight")
plt.close(fig)

# Generate a compact, self-contained chart index.
chart_sections = {
    "Per-step composition at fixed concurrency": [f"time_share_concurrency_{ds}_b{b}.png" for ds in DATASETS for b in BATCHES],
    "Per-step composition at fixed draft width": [f"time_share_k_{ds}_k{k}.png" for ds in DATASETS for k in KS],
    "Absolute stage time": [f"stage_time_concurrency_{ds}.png" for ds in DATASETS],
    "End-to-end performance": ["e2e_throughput_vs_concurrency.png", "e2e_speedup_vs_ar.png", "e2e_latency_vs_concurrency.png", "latency_speedup_vs_ar.png"] + [f"eagle3_throughput_vs_k_{ds}.png" for ds in DATASETS] + [f"eagle3_speedup_vs_k_{ds}.png" for ds in DATASETS],
    "Memory": ["static_memory_by_method.png"] + [f"runtime_kv_memory_{ds}.png" for ds in DATASETS] + ["kv_per_token_cost.png"],
    "Acceptance": ["acceptance_by_position.png"],
}
lines=[]
for section, files in chart_sections.items():
    lines.append(f"### {section}\n")
    for file in files:
        title=file[:-4].replace("_", " ").replace("instructcoder", "InstructCoder").replace("sharegpt", "ShareGPT")
        lines.append(f"**{title}**\n\n![{title}](figures/{file})\n")
(ROOT / "chart_index.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"figures":len(list(FIG.glob("*.png"))),"output":str(FIG),"chart_index":str(ROOT/"chart_index.md")}))

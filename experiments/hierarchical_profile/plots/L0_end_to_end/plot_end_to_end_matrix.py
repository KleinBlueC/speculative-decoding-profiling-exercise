#!/usr/bin/env python3
"""Plot end-to-end throughput and paired speedup trends for EAGLE3 and Ngram."""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1]).resolve()
FIG = ROOT / "figures" / "end_to_end"
FIG.mkdir(parents=True, exist_ok=True)
DATASETS = ("sharegpt", "instructcoder")
BATCHES = (1, 2, 4, 6, 8)
KS = (1, 2, 4, 6, 8)
ALGORITHMS = (("eagle3", "EAGLE3"), ("ngram", "Ngram"))
COLORS = dict(zip(KS, ("#4E79A7", "#F28E2B", "#E15759", "#59A14F", "#B07AA1")))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.dpi": 180})


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main():
    for algo_dir, algo_label in ALGORITHMS:
        base = ROOT / algo_dir
        runs = read_csv(base / "run_summary.csv")
        cells = read_csv(base / "cell_summary.csv")
        run_index = defaultdict(dict)
        for row in runs:
            key = (row["dataset"], int(row["concurrency"]), row["method"], int(row["k"]))
            run_index[key][int(row["repeat"])] = row
        cell_index = {(r["dataset"], int(r["concurrency"]), r["method"], int(r["k"])): r for r in cells}

        def paired_speedups(dataset, batch, k):
            label = f"{algo_label} k{k}"
            ar = run_index[(dataset, batch, "AR", 0)]
            sd = run_index[(dataset, batch, label, k)]
            ratios = []
            for repeat in sorted(ar.keys() & sd.keys()):
                a, s = ar[repeat], sd[repeat]
                if a["source_ids"] != s["source_ids"]:
                    raise ValueError(f"Prompt pairing mismatch: {dataset} B{batch} {label} r{repeat}")
                ratios.append(float(s["tokens_per_second"]) / float(a["tokens_per_second"]))
            if len(ratios) != 5:
                raise ValueError(f"Expected five paired repeats: {dataset} B{batch} {label}; got {len(ratios)}")
            return mean_sd(ratios)

        for dataset in DATASETS:
            # Throughput and paired speedup as concurrency changes.
            for metric in ("throughput", "speedup"):
                fig, ax = plt.subplots(figsize=(8.4, 5.1))
                if metric == "throughput":
                    for k in KS:
                        means, errors = [], []
                        for batch in BATCHES:
                            row = cell_index[(dataset, batch, f"{algo_label} k{k}", k)]
                            means.append(float(row["tokens_per_second_mean"]))
                            errors.append(float(row["tokens_per_second_sd"]))
                        ax.errorbar(BATCHES, means, yerr=errors, marker="o", capsize=2,
                                    linewidth=1.8, color=COLORS[k], label=f"k={k}")
                    ar_means = [float(cell_index[(dataset,b,"AR",0)]["tokens_per_second_mean"]) for b in BATCHES]
                    ar_errors = [float(cell_index[(dataset,b,"AR",0)]["tokens_per_second_sd"]) for b in BATCHES]
                    ax.errorbar(BATCHES, ar_means, yerr=ar_errors, marker="s", capsize=2,
                                linewidth=2, color="#222222", label="AR")
                    ax.set_ylabel("Output throughput (tokens/s)")
                    title = "throughput"
                else:
                    for k in KS:
                        vals = [paired_speedups(dataset, batch, k) for batch in BATCHES]
                        ax.errorbar(BATCHES, [x[0] for x in vals], yerr=[x[1] for x in vals],
                                    marker="o", capsize=2, linewidth=1.8,
                                    color=COLORS[k], label=f"k={k}")
                    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1, label="AR parity")
                    ax.set_ylabel("Paired throughput speedup vs AR (×)")
                    title = "speedup"
                ax.set_xticks(BATCHES, [f"B{b}" for b in BATCHES])
                ax.set_xlabel("Concurrency")
                ax.set_title(f"{dataset.title()} · {algo_label}: {title} vs concurrency")
                ax.grid(alpha=.25); ax.legend(ncol=3, frameon=False)
                fig.tight_layout()
                fig.savefig(FIG / f"{title}_vs_concurrency_{algo_dir}_{dataset}.png", bbox_inches="tight")
                plt.close(fig)

            # Throughput and paired speedup as draft length changes.
            for metric in ("throughput", "speedup"):
                fig, ax = plt.subplots(figsize=(8.4, 5.1))
                for batch in BATCHES:
                    color = plt.cm.viridis((batch - 1) / 7)
                    if metric == "throughput":
                        vals = [cell_index[(dataset,batch,f"{algo_label} k{k}",k)] for k in KS]
                        means = [float(r["tokens_per_second_mean"]) for r in vals]
                        errors = [float(r["tokens_per_second_sd"]) for r in vals]
                    else:
                        vals = [paired_speedups(dataset,batch,k) for k in KS]
                        means = [x[0] for x in vals]; errors = [x[1] for x in vals]
                    ax.errorbar(KS, means, yerr=errors, marker="o", capsize=2,
                                linewidth=1.8, color=color, label=f"B{batch}")
                if metric == "throughput":
                    ax.set_ylabel("Output throughput (tokens/s)")
                else:
                    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1, label="AR parity")
                    ax.set_ylabel("Paired throughput speedup vs AR (×)")
                ax.set_xticks(KS, [f"k={k}" for k in KS])
                ax.set_xlabel("Draft length")
                ax.set_title(f"{dataset.title()} · {algo_label}: {metric} vs draft length")
                ax.grid(alpha=.25); ax.legend(ncol=3, frameon=False)
                fig.tight_layout()
                fig.savefig(FIG / f"{metric}_vs_k_{algo_dir}_{dataset}.png", bbox_inches="tight")
                plt.close(fig)
    print(f"Generated 16 end-to-end figures in {FIG}")


if __name__ == "__main__":
    main()

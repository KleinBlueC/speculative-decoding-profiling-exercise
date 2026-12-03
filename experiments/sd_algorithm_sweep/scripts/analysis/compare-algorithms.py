#!/usr/bin/env python3
"""Join the EAGLE3 and Ngram sweep summaries against their paired AR baselines."""
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get(
    "PROFILE_COMPARE_RESULTS_DIR", ROOT / "results/unified_30prompt_matrix/benchmark"
)).resolve()


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["dataset"], int(row["concurrency"]), int(row["k"])


def main():
    eagle_rows = read(RESULTS / "eagle3" / "cell_summary.csv")
    ngram_rows = read(RESULTS / "ngram" / "cell_summary.csv")
    eagle_ar = {(r["dataset"], int(r["concurrency"])): r for r in eagle_rows if r["method"] == "AR"}
    ngram_ar = {(r["dataset"], int(r["concurrency"])): r for r in ngram_rows if r["method"] == "AR"}
    eagle = {key(r): r for r in eagle_rows if r["method"].startswith("EAGLE3")}
    ngram = {key(r): r for r in ngram_rows if r["method"].startswith("Ngram")}
    if set(eagle) != set(ngram):
        raise SystemExit(f"Matrix key mismatch: EAGLE3={len(eagle)}, Ngram={len(ngram)}")

    fields = ["dataset", "concurrency", "k", "ar_eagle3_tok_s", "eagle3_tok_s",
              "eagle3_speedup_vs_paired_ar", "ar_ngram_tok_s", "ngram_tok_s",
              "ngram_speedup_vs_paired_ar", "higher_speedup_method"]
    output = RESULTS / "summary" / "algorithm_comparison.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for k in sorted(eagle):
            e, n = eagle[k], ngram[k]
            ar_e = eagle_ar[k[:2]]
            ar_n = ngram_ar[k[:2]]
            e_speed, n_speed = float(e["throughput_speedup_vs_ar"]), float(n["throughput_speedup_vs_ar"])
            writer.writerow({
                "dataset": k[0], "concurrency": k[1], "k": k[2],
                "ar_eagle3_tok_s": ar_e["tokens_per_second_mean"],
                "eagle3_tok_s": e["tokens_per_second_mean"],
                "eagle3_speedup_vs_paired_ar": e_speed,
                "ar_ngram_tok_s": ar_n["tokens_per_second_mean"],
                "ngram_tok_s": n["tokens_per_second_mean"],
                "ngram_speedup_vs_paired_ar": n_speed,
                "higher_speedup_method": "EAGLE3" if e_speed >= n_speed else "Ngram",
            })
    print(f"Wrote {len(eagle)} paired algorithm/config rows to {output}")


if __name__ == "__main__":
    main()

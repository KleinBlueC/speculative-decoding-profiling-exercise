# AR / EAGLE3 / Ngram concurrency and draft-length sweep

This experiment compares AR, EAGLE3, and Ngram on fixed InstructCoder and ShareGPT samples. Inputs, plans, checkpoints and scripts are in [`inputs/`](inputs/) and [`scripts/`](scripts/).

## Results layout

- [`results/summary/`](results/summary/) is the primary analysis entry point. Its report compares both SD algorithms against their paired AR baselines and includes the joined per-cell table.
- [`results/ar/`](results/ar/) stores paired AR reference runs, split by experiment: `runs/eagle3_reference/` and `runs/ngram_reference/`.
- [`results/eagle3/`](results/eagle3/) stores EAGLE3 raw runs, its own matrix tables, detailed report, figures, and archived evidence.
- [`results/ngram/`](results/ngram/) stores Ngram raw runs, its own matrix tables, detailed report, and figures.

The method-specific reports are supporting detail; use the unified summary for conclusions across methods. The matrix uses the same five prompts per dataset, B=1/2/4/6/8, k=1/2/4/6/8, and five measured repeats per cell.

## Run and analyze

From the repository root, use the commands in the [root README](../../README.md). Set `PROFILE_MATRIX_SD_KEY=eagle3` or `PROFILE_MATRIX_SD_KEY=ngram_gpu` to run one matrix. The runner writes method runs to the corresponding result directory and paired AR runs to `results/ar/runs/`.

To regenerate Ngram's tables and figures from its raw runs:

```bash
bash experiments/sd_algorithm_sweep/scripts/analyze-ngram-results.sh
```

To regenerate the joined EAGLE3/Ngram comparison table from the two analyzed matrices:

```bash
python3 experiments/sd_algorithm_sweep/scripts/compare-algorithms.py
```

The [unified report](results/summary/REPORT.md) documents the paired-baseline comparison and interpretation. Detailed algorithm-level results are in [EAGLE3](results/eagle3/COMPLETE_RESULTS.md) and [Ngram](results/ngram/REPORT.md). The archived EAGLE3 evidence reproduction command is documented in the [root README](../../README.md#reproduce-the-archived-sweep-analysis).

The integrated English PDF and the academic-style Word report can be rebuilt with `python3 experiments/sd_algorithm_sweep/scripts/build_story_report.py` and `python3 experiments/sd_algorithm_sweep/scripts/build_academic_report.py` after installing `requirements-analysis.txt`. They are written to `output/pdf/` and `output/docx/`, respectively.

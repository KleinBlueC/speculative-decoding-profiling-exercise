# AR / EAGLE3 / Ngram concurrency and draft-length sweep

The selected matrix compares AR, EAGLE3, and Ngram on ShareGPT, CNN/DailyMail, and GSM8K. Earlier InstructCoder/ShareGPT fixed-48-token results are archived; the active runner covers the selected three datasets. Inputs, plans, checkpoints and scripts are in [`inputs/`](inputs/) and [`scripts/`](scripts/).

## Script organization

- `scripts/data/`: create the fixed prompt traces and update the consolidated backup manifest.
- `scripts/runtime/`: one shared matrix runner and the workload profile table used by all datasets and algorithms.
- `scripts/analysis/`: matrix analysis, algorithm comparison, plotting, and archived-result reproduction.
- `scripts/reports/`: report generation.
- `scripts/profiling/`: shared Nsight/vLLM stage hooks.

EAGLE3 and Ngram select their method through `PROFILE_MATRIX_SD_KEY`; they share `run-matrix.sh`, the dataset profiles, and the analyzer. Dataset-specific runtime parameters are centralized in `runtime/workload_profiles.sh`.

## Results layout

- [`results/summary/`](results/summary/) is the primary analysis entry point. Its report compares both SD algorithms against their paired AR baselines and includes the joined per-cell table.
- [`results/ar/`](results/ar/) stores paired AR reference runs, split by experiment: `runs/eagle3_reference/` and `runs/ngram_reference/`.
- [`results/eagle3/`](results/eagle3/) stores EAGLE3 raw runs, its own matrix tables, detailed report, figures, and archived evidence.
- [`results/ngram/`](results/ngram/) stores Ngram raw runs, its own matrix tables, detailed report, and figures.

The method-specific reports are supporting detail; use the unified summary for conclusions across methods. Archived reports use five prompts per dataset. The current sweep uses 30 prompts per dataset, B=1/2/4/6/8, k=1/2/4/6/8, and five measured repeats per cell. ShareGPT uses the first user message from a conversation with multiple user turns; it measures a standalone first-turn request, not a continued chat with history.

## Prompt traces and reproducible sampling

The four fixed 30-sample JSONL traces are grouped in [`inputs/prompt_traces/`](inputs/prompt_traces/). The active matrix uses [`sharegpt_30.jsonl`](inputs/prompt_traces/sharegpt_30.jsonl), [`cnn_dailymail_30.jsonl`](inputs/prompt_traces/cnn_dailymail_30.jsonl), and [`gsm8k_30.jsonl`](inputs/prompt_traces/gsm8k_30.jsonl). The InstructCoder trace is retained for the separate layer/kernel profile. To regenerate the older InstructCoder/ShareGPT traces, download their upstream files from the pinned revisions in `experiment_backup_manifest.json`, then run:

```bash
curl -L 'https://huggingface.co/datasets/likaixin/InstructCoder/resolve/6a778a720284d6520b56bd03d5c3070930d41071/valid.json' -o /tmp/instructcoder_valid.json
curl -L 'https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/192ab2185289094fc556ec8ce5ce1e8e587154ca/ShareGPT_V3_unfiltered_cleaned_split.json' -o /tmp/sharegpt.json
python3 experiments/sd_algorithm_sweep/scripts/data/prepare_prompt_traces.py \
  --instructcoder /tmp/instructcoder_valid.json \
  --sharegpt /tmp/sharegpt.json
```

The script selects 30 InstructCoder instructions and 30 ShareGPT conversations using selection seed `1729`. Both sets cap prompts at 600 characters to fit the configured context window. ShareGPT candidates must start with user-assistant-user turns; greetings and obvious follow-up fragments are excluded. It updates `experiment_backup_manifest.json` with source/output hashes and source indices. The full ShareGPT source is large, so it is not committed. At runtime the runner also checks token length with the model tokenizer, then draws B distinct prompts with seed `base_seed + dataset_salt + B*1000 + repeat*100000`. The default base seed is `1729` (`PROFILE_RANDOM_SEED` can override it). AR and SD have the same dataset salt, B, repeat number, and base seed, so each pair sees the same prompts; different repeats use different deterministic draws. The seed and selected IDs are recorded in each raw result.

### Input and output lengths

Historical InstructCoder/ShareGPT length statistics are retained for audit. ISL was measured after the pinned Qwen3 tokenizer's chat template, including user/assistant framing; per-prompt counts and tokenizer hash are in the `historical_legacy_profile` section of [`experiment_backup_manifest.json`](inputs/experiment_backup_manifest.json).

| Dataset | ISL median (mean) | Reference OSL median (mean) | OSL in this sweep |
|---|---:|---:|---:|
| InstructCoder | 90.5 (95.6) tokens | 92 (106.8) tokens | 48 tokens |
| ShareGPT | 27 (40.0) tokens | 255 (264.5) tokens | 48 tokens |

Reference OSL is counted from InstructCoder's `output` field and each selected ShareGPT conversation's first assistant reply; these answers are not fed to the model. These historical length comparisons describe the fixed 30-prompt pools, not population estimates. The selected matrix instead uses the per-dataset generation caps described below.

## Long-input and long-generation workloads

The selected three-dataset comparison uses [`sharegpt_30.jsonl`](inputs/prompt_traces/sharegpt_30.jsonl), [`cnn_dailymail_30.jsonl`](inputs/prompt_traces/cnn_dailymail_30.jsonl), and [`gsm8k_30.jsonl`](inputs/prompt_traces/gsm8k_30.jsonl). ShareGPT represents short first-turn prompts with medium-length reference replies; CNN/DailyMail stresses prefill with full news articles; GSM8K provides multi-step math reasoning with a moderate output length. Their fixed samples, source revisions, hashes, selected IDs, and token profiles are recorded together in [`experiment_backup_manifest.json`](inputs/experiment_backup_manifest.json). Rebuild CNN and GSM8K traces from the exact source files with:

```bash
curl -L 'https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/3.0.0/test-00000-of-00001.parquet' -o /tmp/cnn_test.parquet
curl -L 'https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet' -o /tmp/gsm8k_test.parquet
curl -L 'https://huggingface.co/Qwen/Qwen3-8B-AWQ/resolve/4da05a8edb55c6046cce95858633b61da07bb79/tokenizer.json' -o /tmp/qwen3_tokenizer.json
python3 -m pip install pyarrow tokenizers
python3 experiments/sd_algorithm_sweep/scripts/data/prepare_long_workload_traces.py \
  --cnn-parquet /tmp/cnn_test.parquet \
  --gsm8k-parquet /tmp/gsm8k_test.parquet \
  --tokenizer-json /tmp/qwen3_tokenizer.json
```

In these fixed pools, ShareGPT ISL is 40 tokens on average (median 27) and first-reply reference OSL is 264.5 (median 255); InstructCoder is 95.6 / 106.8, so ShareGPT gives a clearer short-input / longer-reply contrast. CNN/DailyMail ISL is 802 (median 723); the attached paper reports Qwen3-8B means of 797.5 input / 727.9 generated tokens. GSM8K ISL is 95.6 tokens on average (median 91.5) and its reference solution OSL is 141.0 (median 142), measured on the selected 30 rows. It yields three workload types: dialogue, long-input summarization, and moderate-length mathematical reasoning. GSM8K answers are metadata only; the model receives the problem and a step-by-step instruction.

Run the selected three-dataset matrix:

```bash
docker run --rm --gpus device=0 --ipc=host \
  -v "$PWD/models:/models:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/inputs:/data:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/scripts:/workspace:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/results:/results" \
  -e PROFILE_RUNNER=/workspace/runtime/offline_profile_eagle3_matrix.py \
  -e PROFILE_ANALYZER=/workspace/analysis/analyze_expansion_v3.py \
  -e PROFILE_MATRIX_SD_KEY=eagle3 \
  --entrypoint /bin/bash kleinbluecqh/profile-vllm-sd:profile-tools \
  -lc 'bash /workspace/runtime/run-selected-workloads.sh'
```

The wrapper writes low-instrumentation E2E results under `/results/long_workload_sweep/<dataset>/benchmark/` by default and preserves deterministic per-repeat prompt draws. ShareGPT uses natural stopping with a 1,024-token safety cap and B=1/2/4/6/8; CNN uses an 8,192-token cap and the same batch sizes; GSM8K uses natural stopping with a 2,048-token cap and B=1/2/4/6/8. This cap is well above the selected pool's longest reference solution (360 tokens), while still bounding unusually verbose generations. `PROFILE_SHAREGPT_MAX_TOKENS`, `PROFILE_CNN_MAX_TOKENS`, `PROFILE_GSM8K_MAX_TOKENS`, and matching `*_BATCHES` settings can tune the profiles.

The default `PROFILE_RUN_MODE=benchmark` disables per-stage hooks and CUDA synchronization. `analyze_expansion_v3.py` still reports E2E latency, throughput, and token-exactness; stage timing columns are empty in this mode. For stage diagnosis, use `PROFILE_RUN_MODE=nsys` on a small selection of datasets, batches, and draft lengths; this enables NVTX hooks without the synchronization-based stage timer and writes Nsight reports under a separate `nsys/` result directory. The root README has a sample command. Nsight stage durations can overlap, and nested NVTX ranges must not be added together as if they partitioned E2E time.

## Run and analyze

From the repository root, use the selected three-dataset command in the [root README](../../README.md); it invokes `run-selected-workloads.sh` so each dataset gets its own batch and output settings. Set `PROFILE_MATRIX_SD_KEY=eagle3` or `PROFILE_MATRIX_SD_KEY=ngram_gpu` to choose the speculative method. The archived fixed-48-token InstructCoder/ShareGPT results remain available in the results tree; the current runner is focused on the selected three-dataset matrix.

To regenerate Ngram's tables and figures from its raw runs:

```bash
bash experiments/sd_algorithm_sweep/scripts/analysis/analyze-ngram-results.sh
```

To regenerate the joined EAGLE3/Ngram comparison table from the two analyzed matrices:

```bash
python3 experiments/sd_algorithm_sweep/scripts/analysis/compare-algorithms.py
```

The [unified report](results/summary/REPORT.md) documents the paired-baseline comparison and interpretation. Detailed algorithm-level results are in [EAGLE3](results/eagle3/COMPLETE_RESULTS.md) and [Ngram](results/ngram/REPORT.md). The archived EAGLE3 evidence reproduction command is documented in the [root README](../../README.md#reproduce-the-archived-sweep-analysis).

The integrated English PDF and the academic-style Word report can be rebuilt with `python3 experiments/sd_algorithm_sweep/scripts/reports/build_story_report.py` and `python3 experiments/sd_algorithm_sweep/scripts/reports/build_academic_report.py` after installing `requirements-analysis.txt`. They are written to `output/pdf/` and `output/docx/`, respectively.

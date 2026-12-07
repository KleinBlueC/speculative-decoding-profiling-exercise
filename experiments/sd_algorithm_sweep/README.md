# AR, EAGLE3, and Ngram Matrix

## Scope

The completed matrix compares EAGLE3 and Ngram against paired AR baselines on ShareGPT and InstructCoder. Each dataset has a fixed 30-prompt trace. The matrix uses concurrency B=1/2/4/6/8, draft length k=1/2/4/6/8, and five repeats per cell.

The single source of truth for prompts, hashes, seed derivation, workload limits, algorithm settings, completion status, and result locations is [unified_matrix_plan.json](inputs/unified_matrix_plan.json).

## Directory map

| Path | Contents |
| --- | --- |
| inputs/ | Unified matrix plan and fixed prompt traces |
| scripts/runtime/ | Matrix scheduler, single-cell runner, and centralized defaults (`experiment_defaults.sh`) |
| scripts/analysis/ | Matrix analysis and comparison |
| scripts/profiling/ | Four-phase capture runner and Docker wrapper |
| results/unified_30prompt_matrix/benchmark/ar/ | Paired AR baselines |
| results/unified_30prompt_matrix/benchmark/eagle3/ | EAGLE3 runs and summaries |
| results/unified_30prompt_matrix/benchmark/ngram/ | GPU Ngram runs and summaries |
| results/unified_30prompt_matrix/benchmark/summary/ | Cross-algorithm comparisons |
| results/unified_30prompt_matrix/phase_timing/ | Separate four-phase rerun and derived tables |

## Workloads and runtime limits

| Dataset | Max model length | Max generated tokens | Max batched tokens | EOS handling |
| --- | ---: | ---: | ---: | --- |
| ShareGPT | 1216 | 1024 | 128 | Stop at EOS |
| InstructCoder | 256 | 48 | 128 | Ignore EOS |

The pool seed and runtime base seed are 1729. Each repeat samples B distinct prompts without replacement using the stable dataset/B/repeat seed formula recorded in the unified plan. AR and SD runs for each dataset, batch size, and repeat use the same ordered prompt IDs. CPU KV offloading is disabled. GPU memory utilization is 0.86 by default; three ShareGPT EAGLE3 boundary cells used 0.862, recorded per cell in the results provenance file.

## Run the matrix

Mount a model directory at /models. For EAGLE3, it must contain the target model files and an eagle3 drafter subdirectory. For Ngram, only the target model is needed. Run once with PROFILE_MATRIX_SD_KEY=eagle3 and once with PROFILE_MATRIX_SD_KEY=ngram_gpu.

Replace <repo-root> with the absolute path to this checkout.

~~~bash
docker run --rm --gpus all --ipc=host \
  -v "<repo-root>/models:/models:ro" \
  -v "<repo-root>/experiments/sd_algorithm_sweep/inputs:/data:ro" \
  -v "<repo-root>/experiments/sd_algorithm_sweep/scripts:/workspace:ro" \
  -v "<repo-root>/experiments/sd_algorithm_sweep/results:/results" \
  -e PROFILE_RESULTS_ROOT=/results/unified_30prompt_matrix \
  -e PROFILE_MATRIX_DATASETS="sharegpt instructcoder" \
  -e PROFILE_MATRIX_BATCHES="1 2 4 6 8" \
  -e PROFILE_MATRIX_DRAFT_LENGTHS="1 2 4 6 8" \
  -e PROFILE_MATRIX_SD_KEY=eagle3 \
  -e PROFILE_GPU_UTIL=0.86 \
  -e PROFILE_SHAREGPT_MAX_LEN=1216 \
  -e PROFILE_SHAREGPT_MAX_TOKENS=1024 \
  -e PROFILE_SHAREGPT_MAX_BATCHED_TOKENS=128 \
  -e PROFILE_INSTRUCTCODER_MAX_BATCHED_TOKENS=128 \
  -e PROFILE_RUNNER=/workspace/runtime/run_cell.py \
  -e PROFILE_ANALYZER=/workspace/analysis/analyze_expansion_v3.py \
  --entrypoint /bin/bash kleinbluecqh/profile-vllm-sd:profile-tools \
  -lc 'bash /workspace/runtime/run_matrix.sh'
~~~

Change PROFILE_MATRIX_SD_KEY to ngram_gpu for Ngram. Each method writes its own run data and paired AR baseline beneath the selected results root.

## Four-phase timing

The end-to-end sweep uses low instrumentation. The separate CUDA-synchronized four-phase rerun is stored under results/unified_30prompt_matrix/phase_timing/ and does not overwrite benchmark outputs. It covers 110 dataset/B/method/k configurations with five repeats each.

Provide the target and EAGLE3 drafter directories, then run the wrapper from the repository root:

~~~bash
export PROFILE_TARGET_MODEL_DIR=/path/to/Qwen3-8B-AWQ
export PROFILE_EAGLE3_DRAFTER_DIR=/path/to/AngelSlim-Qwen3-8B-EAGLE3
experiments/sd_algorithm_sweep/scripts/profiling/run_phase_matrix_docker.sh
~~~

The decoded-step summaries are in phase_timing/phase_cell_summary.csv. Raw scheduler events, phase invocations, and prompt-pairing audit are retained alongside them. See [PHASE_TIMING_REPORT.md](results/unified_30prompt_matrix/phase_timing/PHASE_TIMING_REPORT.md) for coverage and measurement definitions. Use the separate [Qwen3 layer/kernel profile study](../qwen3_layer_kernel_profile/README.md) for Nsight layer and kernel attribution.

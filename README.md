# Speculative decoding research

The repository contains two studies: an AR/EAGLE3/Ngram sweep over concurrency and draft length, and a Qwen3-8B-AWQ AR-vs-EAGLE3 layer/kernel profile. Portable Dockerfiles stay at the repository root; each study keeps its own inputs, scripts, and results.

## Repository layout

```text
experiments/
├── sd_algorithm_sweep/
│   ├── inputs/                 # fixed prompt traces in `inputs/prompt_traces/`, plus workload plans and provenance
│   ├── scripts/                # data/, runtime/, analysis/, reports/, profiling/
│   └── results/
│       ├── ar/                 # paired AR reference runs
│       ├── eagle3/              # EAGLE3 runs, detailed analysis, and evidence
│       ├── ngram/               # Ngram runs, detailed analysis, and figures
│       └── summary/             # unified AR/EAGLE3/Ngram report and joined comparison table
└── qwen3_layer_kernel_profile/
    ├── scripts/                 # analysis/ and capture/{nsys,ncu}/
    └── results/                 # AR/EAGLE3 traces, NCU reports, and findings
```

The sweep's result folders are algorithm-oriented. AR reference runs are split by the paired experiment under `results/ar/runs/eagle3_reference/` and `results/ar/runs/ngram_reference/`; EAGLE3 and Ngram each keep their own method runs under their respective `runs/` directory. See the [sweep guide](experiments/sd_algorithm_sweep/README.md) for the folder-level details. The layer/kernel study reuses the fixed prompts under `experiments/sd_algorithm_sweep/inputs/`.

## AR / EAGLE3 / Ngram sweep

The archived results were collected with five InstructCoder and five ShareGPT prompts. The current sweep inputs use 30 prompts per dataset. ShareGPT samples contain the first user question from a multi-turn conversation. At each B and repeat, the runner draws B distinct prompts without replacement using a fixed seed; paired AR and speculative runs use the same prompts, and different repeats use different deterministic draws. See the [sweep guide](experiments/sd_algorithm_sweep/README.md) for rebuilding the traces and the seed policy. The archived comparison of AR, EAGLE3, and Ngram is in [`experiments/sd_algorithm_sweep/results/summary/REPORT.md`](experiments/sd_algorithm_sweep/results/summary/REPORT.md); those reports still describe the five-prompt study.

The selected three-dataset workload comparison is ShareGPT, CNN/DailyMail, and GSM8K: dialogue, long-input summarization, and moderate-length math reasoning. The prior InstructCoder/ShareGPT fixed-48-token sweep remains a separate comparison. The dataset rationale and dedicated runner are documented in the [long-workload guide](experiments/sd_algorithm_sweep/README.md#long-input-and-long-generation-workloads).

The published Docker image is `kleinbluecqh/profile-vllm-sd:profile-tools`. Stage the exact checkpoints listed in [`experiment_backup_manifest.json`](experiments/sd_algorithm_sweep/inputs/experiment_backup_manifest.json), mount Qwen3-8B-AWQ at `/models` and the EAGLE3 drafter at `/models/eagle3`, then run one algorithm at a time from the repository root:

```bash
mkdir -p models experiments/sd_algorithm_sweep/results
IMAGE=kleinbluecqh/profile-vllm-sd:profile-tools
docker run --rm --gpus device=0 --ipc=host \
  -v "$PWD/models:/models:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/inputs:/data:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/scripts:/workspace:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/results:/results" \
  -e PROFILE_RUNNER=/workspace/runtime/offline_profile_eagle3_matrix.py \
  -e PROFILE_ANALYZER=/workspace/analysis/analyze_expansion_v3.py \
  -e PROFILE_LONG_RESULTS_ROOT=/results/selected_three_dataset \
  -e PROFILE_RANDOM_SEED=1729 \
  -e PROFILE_MATRIX_SD_KEY=eagle3 \
  --entrypoint /bin/bash "$IMAGE" -lc 'bash /workspace/runtime/run-selected-workloads.sh'
```

Set `PROFILE_MATRIX_SD_KEY=ngram_gpu` for the Ngram matrix. Use `-lc 'bash /workspace/runtime/run-matrix.sh --smoke'` for a one-cell setup check. The selected three-dataset runner uses a per-dataset batch/output plan and writes low-instrumentation E2E results beneath `/results/selected_three_dataset/<dataset>/benchmark/`; AR pairing data goes into the matching AR result folder. This mode disables stage hooks and per-stage CUDA synchronization. The canonical published image is recorded in [`container-image.json`](experiments/sd_algorithm_sweep/inputs/container-image.json).

For a separate Nsight Systems diagnostic, choose a small case and invoke the matrix runner directly:

```bash
docker run --rm --gpus device=0 --ipc=host \
  -v "$PWD/models:/models:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/inputs:/data:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/scripts:/workspace:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/results:/results" \
  -e PROFILE_RUN_MODE=nsys \
  -e PROFILE_RESULTS_ROOT=/results/diagnostics/cnn \
  -e PROFILE_MATRIX_DATASETS=cnn_dailymail \
  -e PROFILE_MATRIX_BATCHES=1 \
  -e PROFILE_MATRIX_DRAFT_LENGTHS=4 \
  -e PROFILE_MATRIX_SD_KEY=eagle3 \
  --entrypoint /bin/bash "$IMAGE" -lc 'bash /workspace/runtime/run-matrix.sh'
```

This captures paired AR and EAGLE3 k=4 runs beneath `/results/diagnostics/cnn/nsys/`. Nsight captures can perturb timing; use them to inspect stages and kernels, not as the reported throughput numbers.

### Reproduce the archived sweep analysis

The archived EAGLE3 raw evidence is [`evidence.zip`](experiments/sd_algorithm_sweep/results/eagle3/evidence.zip). Rebuild the summary tables and figures without a GPU:

```bash
python3 -m pip install -r experiments/sd_algorithm_sweep/requirements-analysis.txt
bash experiments/sd_algorithm_sweep/scripts/analysis/reproduce-archived-results.sh
python3 experiments/sd_algorithm_sweep/scripts/reports/build_story_report.py
python3 experiments/sd_algorithm_sweep/scripts/reports/build_academic_report.py
```

The integrated English PDF is written to `output/pdf/SD_When_Why_Profile_Bottleneck_Report.pdf`. The academic-style Word report is written to `output/docx/Speculative_Decoding_When_Why_Profiling_Study.docx`.

## Qwen3-8B-AWQ AR vs EAGLE3 layer/kernel profile

This is a separate B=1, EAGLE3 k=2 versus AR case study using Nsight Systems for layer attribution and Nsight Compute for the selected kernel counters. The locally validated image is `kleinbluecqh/profile-vllm-sd:profile-tools`; it contains Nsys and NCU. The case commands, sample choice, and capture flow are in [`qwen3_layer_kernel_profile/README.md`](experiments/qwen3_layer_kernel_profile/README.md). The resulting report and raw profiles are in [`qwen3_layer_kernel_profile/results/RESULTS.md`](experiments/qwen3_layer_kernel_profile/results/RESULTS.md).

The published image is `kleinbluecqh/profile-vllm-sd:profile-tools`; pull it with `docker pull kleinbluecqh/profile-vllm-sd:profile-tools`. It includes Nsight Systems and Nsight Compute and was validated on the RTX 4060. The root [`Dockerfile`](Dockerfile) remains an optional rebuild path; it installs different Nsight versions and has not been validated on this WSL host. The canonical tag is recorded in [`container-image.json`](experiments/sd_algorithm_sweep/inputs/container-image.json).

# Speculative decoding research

The repository contains two studies: an AR/EAGLE3/Ngram sweep over concurrency and draft length, and a Qwen3-8B-AWQ AR-vs-EAGLE3 layer/kernel profile. Portable Dockerfiles stay at the repository root; each study keeps its own inputs, scripts, and results.

## Repository layout

```text
experiments/
├── sd_algorithm_sweep/
│   ├── inputs/                 # fixed InstructCoder / ShareGPT samples and plans
│   ├── scripts/                # run, analyze, plot, and reproduce tools
│   └── results/
│       ├── ar/                 # paired AR reference runs
│       ├── eagle3/              # EAGLE3 runs, detailed analysis, and evidence
│       ├── ngram/               # Ngram runs, detailed analysis, and figures
│       └── summary/             # unified AR/EAGLE3/Ngram report and joined comparison table
└── qwen3_layer_kernel_profile/
    ├── scripts/                 # Nsys export, NCU capture, and analysis
    └── results/                 # AR/EAGLE3 traces, NCU reports, and findings
```

The sweep's result folders are algorithm-oriented. AR reference runs are split by the paired experiment under `results/ar/runs/eagle3_reference/` and `results/ar/runs/ngram_reference/`; EAGLE3 and Ngram each keep their own method runs under their respective `runs/` directory. See the [sweep guide](experiments/sd_algorithm_sweep/README.md) for the folder-level details. The layer/kernel study reuses the fixed prompts under `experiments/sd_algorithm_sweep/inputs/`.

## AR / EAGLE3 / Ngram sweep

The archived study compares AR, EAGLE3, and Ngram on five InstructCoder and five ShareGPT samples, across B=1/2/4/6/8 and k=1/2/4/6/8, with five repeats. The unified comparison of AR, EAGLE3, and Ngram is in [`experiments/sd_algorithm_sweep/results/summary/REPORT.md`](experiments/sd_algorithm_sweep/results/summary/REPORT.md), with all 50 paired dataset/concurrency/k rows in [`algorithm_comparison.csv`](experiments/sd_algorithm_sweep/results/summary/algorithm_comparison.csv). The complete synthesis is [`COMPLETE_RESULTS.md`](experiments/sd_algorithm_sweep/results/summary/COMPLETE_RESULTS.md). Algorithm-specific diagnostics are in [`EAGLE3`](experiments/sd_algorithm_sweep/results/eagle3/COMPLETE_RESULTS.md) and [`Ngram`](experiments/sd_algorithm_sweep/results/ngram/REPORT.md).

The public runtime image is `kleinbluecqh/profile-vllm-sd:latest`. Stage the exact checkpoints listed in [`provenance.json`](experiments/sd_algorithm_sweep/inputs/provenance.json), mount Qwen3-8B-AWQ at `/models` and the EAGLE3 drafter at `/models/eagle3`, then run one algorithm at a time from the repository root:

```bash
mkdir -p models experiments/sd_algorithm_sweep/results
IMAGE=kleinbluecqh/profile-vllm-sd:latest
docker run --rm --gpus device=0 --ipc=host \
  -v "$PWD/models:/models:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/inputs:/data:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/scripts:/workspace:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/results:/results" \
  -e PROFILE_RUNNER=/workspace/offline_profile_eagle3_matrix.py \
  -e PROFILE_ANALYZER=/workspace/analyze_expansion_v3.py \
  -e PROFILE_MATRIX_SD_KEY=eagle3 \
  --entrypoint /bin/bash "$IMAGE" -lc 'bash /workspace/run-matrix.sh'
```

Set `PROFILE_MATRIX_SD_KEY=ngram_gpu` for the Ngram matrix. Use `-lc 'bash /workspace/run-matrix.sh --smoke'` for a one-cell setup check. Runs and analysis are written beneath the corresponding algorithm folder; AR pairing data goes into the AR result folder. Existing public `:latest` and local `:profile-tools` image details are recorded in [`container-image.json`](experiments/sd_algorithm_sweep/inputs/container-image.json).

### Reproduce the archived sweep analysis

The archived EAGLE3 raw evidence is [`evidence.zip`](experiments/sd_algorithm_sweep/results/eagle3/evidence.zip). Rebuild the summary tables and figures without a GPU:

```bash
python3 -m pip install -r experiments/sd_algorithm_sweep/requirements-analysis.txt
bash experiments/sd_algorithm_sweep/scripts/reproduce-archived-results.sh
python3 experiments/sd_algorithm_sweep/scripts/build_story_report.py
python3 experiments/sd_algorithm_sweep/scripts/build_academic_report.py
```

The integrated English PDF is written to `output/pdf/SD_When_Why_Profile_Bottleneck_Report.pdf`. The academic-style Word report is written to `output/docx/Speculative_Decoding_When_Why_Profiling_Study.docx`.

## Qwen3-8B-AWQ AR vs EAGLE3 layer/kernel profile

This is a separate B=1, EAGLE3 k=2 versus AR case study using Nsight Systems for layer attribution and Nsight Compute for the selected kernel counters. The locally validated image is `kleinbluecqh/profile-vllm-sd:profile-tools`; it contains Nsys and NCU. The case commands, sample choice, and capture flow are in [`qwen3_layer_kernel_profile/README.md`](experiments/qwen3_layer_kernel_profile/README.md). The resulting report and raw profiles are in [`qwen3_layer_kernel_profile/results/RESULTS.md`](experiments/qwen3_layer_kernel_profile/results/RESULTS.md).

The profile image's public pull path is `kleinbluecqh/profile-vllm-sd:profile-tools`; publication is pending. Once uploaded, pull it with `docker pull kleinbluecqh/profile-vllm-sd:profile-tools`. The matching local image has been validated on the RTX 4060 and was used for the recorded case. For a portable rebuild from the public CUDA base, use the root [`Dockerfile`](Dockerfile) with the same tag. That standalone network build has not been validated on this WSL host and pins different Nsight versions; both image versions are listed in [`container-image.json`](experiments/sd_algorithm_sweep/inputs/container-image.json).

# Speculative Decoding Profiling on RTX 4060

When does EAGLE3 lose its throughput advantage over autoregressive decoding, and why? This repository contains the final RTX 4060 experiment. It sweeps concurrency and draft length, then uses decode-step timing and token acceptance to explain the crossover.

[Full report and figures](results/REPORT.md) · [Cell summary](results/cell_summary.csv) · [Completion and correctness](results/matrix_status.json)

## Experiment

- RTX 4060 8 GiB, Qwen3-8B-AWQ, EAGLE3, vLLM 0.32.0, PyTorch 2.13.0+cu130.
- Five fixed prompts from each of InstructCoder and ShareGPT. Client concurrency B = 1, 2, 4, 6, 8. Draft length k = 1, 2, 4, 6, 8, plus AR. Five repeats per cell.
- The archived run completed all 60 cells and 300 repeats. All 250 EAGLE3 comparisons matched paired AR token IDs.
- At B8, k=2 reached about 1.3× AR throughput, while k=8 fell to about 0.8×. In InstructCoder decode-only steps at B8, increasing k from 2 to 8 raised draft plus verify time from 28.7 to 62.2 ms. The accepted share of proposed tokens fell from 43% to 13%.

## Rerun the GPU matrix

Use Linux x86-64 Docker with NVIDIA GPU passthrough and a CUDA 13 compatible host driver. Stage the exact model revisions from [provenance.json](inputs/provenance.json). Place Qwen3-8B-AWQ files under `models/` and the EAGLE3 drafter under `models/eagle3/`.

Set `IMAGE` to `profile-vllm-sd:latest` if the local image is loaded or to `kleinbluec/profile-vllm-sd:latest` when that tag is available to your Docker Hub account. The supplied Dockerfile can also rebuild from the archived local source image `csci5540-4060:local4060` using `docker build -t profile-vllm-sd:latest .`.

```bash
IMAGE=profile-vllm-sd:latest
mkdir -p runs
docker run --rm --gpus device=0 --ipc=host \
  -v "$PWD/models:/models:ro" -v "$PWD/inputs:/data:ro" \
  -v "$PWD/runs:/results" "$IMAGE" --smoke
```

Remove `--smoke` to run all 60 cells. Completed cells are skipped on resume. Start with an empty `runs/` when switching GPUs or runtimes. The archived results were collected with image `csci5540-4060:local4060` (ID starting `a8b8c6890998`). The slim runtime preserves the software versions and experiment procedure. Timings depend on the GPU and runtime.

## Rebuild the archived analysis without a GPU

```bash
python3 -m zipfile -e results/evidence.zip replay
PROFILE_RESULTS_DIR=replay python3 scripts/analyze_expansion_v3.py
python3 -m pip install -r requirements-analysis.txt
python3 scripts/plot_trends.py replay
```

`results/evidence.zip` holds the recorded outputs, phase timing, acceptance events, and the allocator log lines required by the analyzer. The checked-in CSVs and PNGs are ready to read. The plotting script reads theoretical per-token KV parameters from `inputs/kv_model.json`. The GPU runtime does not require Matplotlib.

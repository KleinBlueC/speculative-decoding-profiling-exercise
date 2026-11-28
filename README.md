# Speculative Decoding Profiling on RTX 4060

When does EAGLE3 lose its throughput advantage over autoregressive decoding, and why? This repository contains the final RTX 4060 experiment. It sweeps concurrency and draft length, then uses decode-step timing and token acceptance to explain the crossover.

[Full report and figures](results/REPORT.md) · [Chinese results synthesis](results/COMPLETE_RESULTS.md) · [Cell summary](results/cell_summary.csv) · [Completion and correctness](results/matrix_status.json)

## Experiment

- RTX 4060 8 GiB, Qwen3-8B-AWQ, EAGLE3, vLLM 0.32.0, PyTorch 2.13.0+cu130.
- Five fixed prompts from each of InstructCoder and ShareGPT. Client concurrency B = 1, 2, 4, 6, 8. Draft length k = 1, 2, 4, 6, 8, plus AR. Five repeats per cell.
- The archived run completed all 60 cells and 300 repeats. All 250 EAGLE3 comparisons matched paired AR token IDs.
- At B8, k=2 reached about 1.3× AR throughput, while k=8 fell to about 0.8×. In InstructCoder decode-only steps at B8, increasing k from 2 to 8 raised draft plus verify time from 28.7 to 62.2 ms. The accepted share of proposed tokens fell from 43% to 13%.

## Rerun the GPU matrix

Use Linux x86-64 Docker with NVIDIA GPU passthrough and a CUDA 13 compatible host driver. Stage the exact model revisions from [provenance.json](inputs/provenance.json). Place Qwen3-8B-AWQ files under `models/` and the EAGLE3 drafter under `models/eagle3/`.

The measured slim release image is recorded in [container-image.json](inputs/container-image.json). Its 4.28 GB compressed archive is kept outside this code repository at `C:/Users/Administrator/Desktop/CSCI5540-4060-slim/csci5540-4060-matrix-slim.tar.gz`; load it with `docker load -i <archive>` and use `csci5540-4060:matrix-slim`. The repo's Dockerfile is the build recipe, but rebuilding it requires the original local source image `csci5540-4060:local4060`; it is not a standalone clean-room build context. The Docker Hub tag `kleinbluec/profile-vllm-sd:latest` currently returns 401 to anonymous pulls, so do not rely on it unless it is published or you have access to that private repository.

```bash
IMAGE=csci5540-4060:matrix-slim
mkdir -p runs
docker run --rm --gpus device=0 --ipc=host \
  -v "$PWD/models:/models:ro" -v "$PWD/inputs:/data:ro" \
  -v "$PWD/runs:/results" "$IMAGE" --smoke
```

Remove `--smoke` to run all 60 cells. Completed cells are skipped on resume. Start with an empty `runs/` when switching GPUs or runtimes. The archived results were collected with image `csci5540-4060:local4060` (ID starting `a8b8c6890998`). The slim image preserves the software versions and experiment procedure. Timings depend on the GPU and runtime.

## Rebuild the archived analysis without a GPU

This recreates every derived CSV and all 35 PNGs from the archived raw evidence, checks the CSV rows against the checked-in data, and verifies that the PNGs are byte-identical. It also leaves the expanded raw evidence and generated outputs in `reproduced-results/`.

```bash
python3 -m pip install -r requirements-analysis.txt
scripts/reproduce-archived-results.sh
```

`results/evidence.zip` holds the recorded outputs, phase timing, acceptance events, and allocator log lines required by the analyzer. The report and charts are included in the repository; this command verifies that the included data and figures are reconstructible from the archived run evidence. The plotting script reads theoretical per-token KV parameters from `inputs/kv_model.json`. The GPU runtime does not require Matplotlib.

For a fresh GPU run, mount the exact models and traces as described above. The full raw model weights are intentionally external and their exact revisions and checksums are recorded in [provenance.json](inputs/provenance.json).

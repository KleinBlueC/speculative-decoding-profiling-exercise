# Qwen3-8B-AWQ layer/kernel profile: AR vs EAGLE3

This directory holds a standalone, single-case profiling study. It compares AR and EAGLE3 on the same InstructCoder sample, then traces target decoder layers to a CUDA kernel with Nsight Systems and Nsight Compute.

## Fixed case

- GPU: RTX 4060 8 GiB.
- Target: Qwen3-8B-AWQ; draft model: the same EAGLE3 checkpoint used by the main matrix.
- Prompt: `instructcoder-valid-465` (first row of `experiments/sd_algorithm_sweep/inputs/instructcoder_5_unique.jsonl`). The runner limits the trace to one prompt.
- Concurrency: B=1.
- EAGLE3 draft length: k=2; AR uses k=0.
- Greedy generation, max 48 output tokens, one measured repeat, 8-token warmup.
- Layer ranges: `target_layer_N`, `target_layer_N_attention`, and `target_layer_N_mlp`, emitted by `stage_hooks.py`.

## Image

The recorded case used the locally validated tag `kleinbluecqh/profile-vllm-sd:profile-tools`, with vLLM 0.32.0 / PyTorch 2.13.0+cu130, Nsight Systems 2025.5.1 and Nsight Compute 2025.3.1. This is the intended public tag; the owner plans to upload it. After upload, use `docker pull kleinbluecqh/profile-vllm-sd:profile-tools`. As a fallback, the portable root Dockerfile builds from the public CUDA base and installs Nsys/NCU; its Nsight versions are listed in [`container-image.json`](../sd_algorithm_sweep/inputs/container-image.json). The public `:latest` runtime tag does not include Nsight tools.

## Stage 1: AR/EAGLE3 layer and kernel attribution with Nsys

Run from the repository root. The models are mounted from the existing local Docker volume; shared matrix inputs and runner scripts, fine-grained scripts, and profiling results are mounted from their respective experiment folders.

```bash
IMAGE=kleinbluecqh/profile-vllm-sd:profile-tools
docker run --rm --gpus device=0 --ipc=host \
  -v csci4060-slim-model-validation:/models:ro \
  -v "$PWD/experiments/sd_algorithm_sweep/inputs:/data:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/scripts:/workspace:ro" \
  -v "$PWD/experiments/qwen3_layer_kernel_profile/scripts:/case:ro" \
  -v "$PWD/experiments/qwen3_layer_kernel_profile/results:/results" \
  --entrypoint /bin/bash "$IMAGE" -lc \
  'bash /case/run_nsys_case.sh ar && bash /case/run_nsys_case.sh eagle3'
```

Each run captures the complete vLLM process tree with Nsys. A capture-range filter is deliberately not used: in this WSL vLLM setup the measured-generation NVTX marker is in the parent process, while CUDA work runs in the engine worker. `analyze_nsys.py` uses Nsys built-in `nvtx_gpu_proj_sum` and `nvtx_kern_sum` reports filtered to the decode-only window. The hooks emit per-layer, attention, and MLP ranges. Since layer and child ranges are nested, **do not add the layer, attention, and MLP totals together**. Raw overlap between CPU NVTX timestamps and asynchronous CUDA kernel timestamps is not a valid layer-attribution method.

Run the measured-window attribution script after both traces:

```bash
python3 experiments/qwen3_layer_kernel_profile/scripts/analyze_nsys.py
```

This writes the measured summary, layer projections, kernel summaries, and NCU launch selection tables to `experiments/qwen3_layer_kernel_profile/results/`. For this captured case, decode-only projection identifies layer 0 as the largest of 36 target decoder layers in both AR and EAGLE3. The dominant kernel family there is the same Qwen Marlin quantized linear projection. The report documents a prior raw-overlap analysis as superseded; do not use its old layer 10 / layer 29 selection.

## Stage 2: hotspot kernel counters with NCU

After reviewing the Nsys summaries, run NCU against the leading kernel found in that layer, once for AR and once for EAGLE3. WSL's multi-process vLLM worker does not reliably honor NCU NVTX range filtering, so the runner selects the kernel signature and skips to the corresponding occurrence counted from the Nsys trace. For the recorded run:

```bash
docker run --rm --gpus device=0 --ipc=host \
  -v csci4060-slim-model-validation:/models:ro \
  -v "$PWD/experiments/sd_algorithm_sweep/inputs:/data:ro" \
  -v "$PWD/experiments/sd_algorithm_sweep/scripts:/workspace:ro" \
  -v "$PWD/experiments/qwen3_layer_kernel_profile/scripts:/case:ro" \
  -v "$PWD/experiments/qwen3_layer_kernel_profile/results:/results" \
  --entrypoint /bin/bash kleinbluecqh/profile-vllm-sd:profile-tools -lc \
  'bash /case/run_ncu_hot_layer.sh ar 0 "Marlin.*[(]int[)]256, [(]int[)]1, [(]int[)]8, [(]int[)]8, [(]bool[)]1" 1296 /results/ncu_ar_layer_0_decode_hot && bash /case/run_ncu_hot_layer.sh eagle3 0 "Marlin.*[(]int[)]256, [(]int[)]1, [(]int[)]8, [(]int[)]8, [(]bool[)]1" 864 /results/ncu_eagle3_layer_0_decode_hot'
```

The script collects one matching launch with the full NCU metric set and stores `.ncu-rep` plus raw metrics. The kernel signature and Nsys-derived launch skip are saved alongside each report. NCU replay perturbs execution; use Nsys for timing and NCU for bottleneck counters.

## Required evidence and interpretation

The completed findings are in [`results/RESULTS.md`](results/RESULTS.md). Raw `.nsys-rep`, SQLite exports, `.ncu-rep`, logs, CSV/text summaries, and the report are retained under `experiments/qwen3_layer_kernel_profile/results/`.

The current decode-only reports are directly under `experiments/qwen3_layer_kernel_profile/results/`. Earlier exploratory NCU captures are preserved under `results/superseded/` and are not used in the report conclusions.

# Speculative Decoding Profiling

**When does speculative decoding accelerate generation, and where does the extra work go when it slows down?**

This project profiles Qwen3-8B-AWQ on an NVIDIA RTX 4060 (8 GiB). It compares autoregressive decoding (AR), EAGLE-3, and GPU N-gram across batch sizes and draft lengths, then follows selected cases from output throughput to GPU kernel counters.

[**Reproduce the experiments**](REPRODUCING.md) · [L0 matrix audit](experiments/sd_algorithm_sweep/results/unified_30prompt_matrix/MATRIX_AUDIT.md) · [Docker image](https://hub.docker.com/r/kleinbluecqh/profile-vllm-sd/tags)

![Inverted pyramid showing five levels of speculative decoding profiling, from end-to-end throughput to hardware counters for a selected GPU kernel launch](docs/assets/profiling-hierarchy.svg)

## How the analysis fits together

| Level | Measurement | What it explains |
| --- | --- | --- |
| **L0 · End to end** | Paired output throughput and generation wall time across batch size **B** and draft length **K** | Where speculation speeds up or slows down generation |
| **L1 · Scheduler step** | Accepted draft tokens and time spent drafting, verifying, and sampling | Whether speculative work is repaid by the tokens committed |
| **L2 · Model layer** | CUDA activity attributed to layer ranges in Nsight Systems | Whether GPU activity is concentrated in a few layers or distributed across the model |
| **L3 · CUDA kernel** | Kernel names, launch geometry, durations, and counts from the L2 trace | Which operations account for the accumulated kernel time |
| **L4 · Hardware counters** | Nsight Compute counters for a selected launch | How that launch uses compute and memory resources |

L0 uses 30 fixed prompts each from ShareGPT and InstructCoder, with **B** and **K** drawn from 1, 2, 4, 6, and 8. Each cell has five measured repeats and a prompt-paired AR baseline. The deeper profiles use selected prompt-matched cases. Their layer spans, kernel sums, and launch counters each measure a different scope.

## Run or explore

- **Run the workflow.** The [reproduction guide](REPRODUCING.md) covers the pinned image, checkpoint mounts, a single-GPU smoke run, the full L0 matrix, and the L1–L4 commands. It also covers changing GPU and lists the assets required for the newer workflow.
- **Browse the matrix.** See the [experiment plan](experiments/sd_algorithm_sweep/inputs/unified_matrix_plan.json) and the [EAGLE-3](experiments/sd_algorithm_sweep/results/unified_30prompt_matrix/benchmark/eagle3/cell_summary.csv) and [N-gram](experiments/sd_algorithm_sweep/results/unified_30prompt_matrix/benchmark/ngram/cell_summary.csv) summaries.
- **Inspect a GPU case study.** The [single-prompt AR/EAGLE-3 case study](experiments/qwen3_layer_kernel_profile/results/case_study_single_prompt/RESULTS.md) includes layer attribution and selected kernel measurements from the published dataset.

The current GitHub checkout includes the archived matrix and GPU case study. The newer hierarchy runner and paper-specific data bundle are described in the reproduction guide, which identifies what must be present locally to regenerate those results.

# Speculative Decoding Profiling

This repository contains two studies: an AR/EAGLE3/Ngram end-to-end matrix and a Qwen3-8B-AWQ AR-versus-EAGLE3 layer/kernel case study.

## End-to-end matrix

The completed matrix uses 30 fixed prompts from ShareGPT and 30 from InstructCoder. It covers B=1/2/4/6/8, EAGLE3 and Ngram draft lengths k=1/2/4/6/8, and five repeats per cell, with paired AR baselines. The canonical configuration is in [unified_matrix_plan.json](experiments/sd_algorithm_sweep/inputs/unified_matrix_plan.json).

Raw runs, cell summaries, the algorithm comparison table, and validation audit are in [the unified matrix results](experiments/sd_algorithm_sweep/results/unified_30prompt_matrix/). Four-phase timing is in the same result tree under phase_timing/; the separate layer/kernel study contains Nsight attribution.

See the [sweep guide](experiments/sd_algorithm_sweep/README.md) for runtime limits and reproduction instructions.

## Layer and kernel profile

The separate B=1 EAGLE3 k=2 case study uses Nsight Systems for layer attribution and Nsight Compute for selected kernel counters. Its procedure and findings are in the [profile guide](experiments/qwen3_layer_kernel_profile/README.md) and [profile results](experiments/qwen3_layer_kernel_profile/results/case_study_single_prompt/RESULTS.md).

## Container image

The published image is kleinbluecqh/profile-vllm-sd:profile-tools. Pull it with:

~~~bash
docker pull kleinbluecqh/profile-vllm-sd:profile-tools
~~~

It contains vLLM, Nsight Systems, and Nsight Compute. The local checkpoints must be mounted at runtime; they are not included in the image. The image was validated on an RTX 4060 with 8 GiB of VRAM.

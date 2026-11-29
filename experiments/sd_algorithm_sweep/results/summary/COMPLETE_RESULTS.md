# AR / EAGLE3 / Ngram: Integrated Results

## Research question and conclusion

This study compares AR, EAGLE3, and Ngram on an RTX 4060 with Qwen3-8B-AWQ and two fixed prompt sets. It measures how concurrency B and draft length k affect end-to-end throughput, phase timing, and memory.

**EAGLE3 delivers the strongest and most stable relative throughput gains in this matrix, especially at k=2. Ngram has lower draft-compute and static-memory costs, but smaller and more prompt-sensitive gains. Both methods can lose to AR with long drafts at high concurrency.** There is no single failure threshold: the boundary depends on algorithm, k, proposal yield, verifier cost, and available resources.

## End-to-end comparison

The table selects the best measured k for each algorithm at each concurrency. Speedups are computed against the corresponding paired AR baseline.

| Dataset | B | Best EAGLE3 | Best Ngram |
|---|---:|---:|---:|
| InstructCoder | 1 | k2, 1.44x | k8, 1.25x |
| InstructCoder | 2 | k2, 1.43x | k6, 1.25x |
| InstructCoder | 4 | k2, 1.44x | k1, 1.15x |
| InstructCoder | 6 | k2, 1.33x | k2, 1.06x |
| InstructCoder | 8 | k2, 1.30x | k1, 1.05x |
| ShareGPT | 1 | k1, 1.29x | k4, 1.12x |
| ShareGPT | 2 | k2, 1.35x | k2, 1.13x |
| ShareGPT | 4 | k2, 1.30x | k6, 1.22x |
| ShareGPT | 6 | k2, 1.37x | k1, 1.09x |
| ShareGPT | 8 | k2, 1.35x | k1, 1.06x |

EAGLE3 k2 delivers 1.30-1.44x on InstructCoder and 1.28-1.37x on ShareGPT across B1-B8. At k8, both methods are below AR at B6 and B8: EAGLE3 is 0.89x at B6 and 0.79-0.80x at B8; Ngram is 0.87-0.88x at B6 and 0.67-0.70x at B8. The result is not that all SD fails at high concurrency: EAGLE3 k2 still reaches 1.30-1.35x at B8.

The full 50-row dataset x B x k comparison is in [algorithm_comparison.csv](algorithm_comparison.csv). It preserves separate AR throughput columns for the EAGLE3 and Ngram paired runs. Compare each SD speedup to its own paired AR baseline; do not treat absolute throughput from separate run batches as a simultaneous head-to-head measurement.

## Why the methods differ

### EAGLE3: stable proposal gains, but long drafts add drafter cost

For InstructCoder at B8, increasing EAGLE3 from k2 to k8 raises mean decode-only step time from 36.17 ms to 70.34 ms (+94.5%). Drafting grows from 6.10 ms to 23.97 ms (+293%) and verification from 22.64 ms to 38.22 ms (+68.8%). Sampling/rejection changes from 0.59 ms to 0.67 ms. The accepted fraction of proposed tokens falls from 43.1% to 13.2%, while speedup changes from 1.30x to 0.80x. More draft and verification work is not repaid by accepted progress.

### Ngram: cheap proposal generation, but low-yield proposals still consume verification

Ngram loads no separate learned drafter checkpoint, so target weights remain near 5.71 GiB. At B8, drafting is about 0.3-0.5% of decode-step time, while verification is about 74-83%. Increasing k2 to k8 raises decode-only mean step time by about 50% on InstructCoder and 63% on ShareGPT. The pooled accepted-proposal-position rate falls from 7.7% to 2.5% and from 3.4% to 1.0%, respectively. Lookup is cheap, but low-yield candidates are still sent to the target verifier.

These acceptance percentages count accepted proposed positions; they are not the fraction of all output tokens generated speculatively and are not a standalone throughput predictor.

## Memory and hardware bottleneck

- AR/Ngram target loaded weights are about 5.71 GiB; EAGLE3 is about 6.45 GiB, adding roughly 0.74 GiB of static weights.
- vLLM reports about 7.3-7.4k tokens of KV capacity for AR and about 1.7-1.8k for most EAGLE3 cells. These are allocator capacity values, not measured per-request KV use. All selected short-context cells completed without OOM.
- Macro phase timing identifies verification as the dominant measured phase; EAGLE3 adds substantial drafting as k grows. Sampling/rejection is small.
- The separate Nsight case study identifies target-model dense matrix kernels as the dominant cumulative GPU work and finds tiny n-gram lookup/rejection kernels. It supports the interpretation that target-model verification is expensive, but its profile workload differs from the full matrix; its kernel percentages must not be assigned to every sweep cell.
- Existing Nsight Systems results cannot establish whether the 4060's largest kernels are compute-bound or bandwidth-bound. The report does not claim the same kernel proportions on H100/H200.

## Evidence scope

Each method matrix uses five fixed prompts from InstructCoder and five from ShareGPT, B=1/2/4/6/8, k=1/2/4/6/8, five repeats per cell, and up to 48 output tokens. EAGLE3 and Ngram each completed 60/60 cells and 300/300 measured runs; all 250/250 SD outputs were token-exact against that method's paired AR outputs. For B>5, the five prompts cycle to fill the batch.

This characterizes the measured prompt subsets and vLLM setup, not a universal production threshold. See [EAGLE3 complete results](../eagle3/COMPLETE_RESULTS.md), [EAGLE3 trend figures](../eagle3/REPORT.md), [Ngram detailed report](../ngram/REPORT.md), and the [Qwen3 layer/kernel case study](../../qwen3_layer_kernel_profile/results/RESULTS.md).

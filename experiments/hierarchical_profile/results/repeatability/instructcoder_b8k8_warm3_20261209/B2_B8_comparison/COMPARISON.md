# Warm3 paired B2K2 vs B8K8 comparison

All points use the same eight InstructCoder prompt IDs. Each method returns 48 tokens per request. For B8, all eight requests run together. For B2, the same eight requests run as four sequential two-request microbatches. L0 uses five measured repeats after three 48-token warmups on the exact measurement prompts. L1–L4 use the same source IDs, warmup policy, Qwen3-8B-AWQ/EAGLE-3 weights, vLLM 0.32.0, eager mode, and RTX 4060.

## Findings

- L0 reverses with batch size: B2K2 has a paired speed ratio of 1.61x; B8K8 is 0.50x. Both methods produce 384 tokens in each repeat, and AR/EAGLE-3 token IDs match across all eight prompts in all five repeats.
- L1: EAGLE-3 acceptance is 48.7% at B2K2 and 15.7% at B8K8. At B2K2, target-verification phases fall while a smaller drafting phase is added. At B8K8, target verification remains the largest measured phase, but drafting is substantial and the total scheduler-step count matches AR.
- L2: target GPU activity is broadly spread over all 36 target layers; normalized layer-share CV ranges from 6.4% to 8.7%. The layerwise result does not identify one layer as the main source of the B8 slowdown.
- L3: decode-only cumulative kernel time per output token is 9.68 vs 7.00 ms at B2 (AR vs EAGLE-3), and 2.53 vs 6.70 ms at B8. Kernel sums are cumulative GPU execution durations, not wall time.
- L4 profiles one exact shared demangled kernel signature and launch grid per method at each operating point. B2 paired Marlin launch times are about 56.5/57.1 us (AR/EAGLE-3); B8 matched launch times are about 155.7/307.7 us. This is a hotspot-level observation, not a whole-workload bottleneck classification.

## Data-quality notes

- One B2 pair-4 EAGLE-3 L2 capture was a non-repeatable kernel-time outlier: its decode-only kernel sum was 1.637 s; a same-prompt warm3 recapture was 0.640 s, consistent with the other B2 EAGLE-3 captures (0.645–0.711 s). The first capture is retained but excluded from grouped L2/L3 values; both files remain available for audit.
- L4 originally selected a B8 CUTLASS projection kernel whose grid differed between AR and EAGLE-3. The selection logic now requires exact demangled name plus grid/block geometry for a matched pair. The replacement B8 pair uses the same Marlin signature and 24x1x1 grid in both methods.
- L4 uses one replayed kernel launch per method and is not sufficient to assert that the complete decode workload is compute-bound or memory-bound.

## Files

- L0_paired_benchmark.csv: per-repeat matched E2E latencies and speed ratios.
- L1_phase_comparison.csv, L1_acceptance.csv: step-phase and acceptance data.
- L2_layer_distribution.csv, L2_layer_summary.csv: normalized per-layer projection.
- L3_exact_kernel_comparison.csv, L3_kernel_summary.csv: exact demangled kernel symbols and decode-only aggregate.
- L4_ncu_matched_launch.csv: counters from matched signature/geometry single-launch NCU captures.

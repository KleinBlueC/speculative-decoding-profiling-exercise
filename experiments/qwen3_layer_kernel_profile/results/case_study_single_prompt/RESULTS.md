# RTX 4060 fine-grained EAGLE3 case study

## Finding

In one matched InstructCoder run (B=1, Qwen3-8B-AWQ, 48 output tokens), EAGLE3 k=2 completed in **1.733 s**, versus **2.193 s** for AR: **1.27× speedup**. The trace shows the mechanism: EAGLE3 used 29 target forwards rather than 48 (39.6% fewer), with 28 decode/verify steps processing three scheduled tokens each. Its target-forward GPU kernel sum fell 25.6%, while added draft work raised total GPU kernel duration by 31.1%. The layer and kernel analysis finds no evidence that EAGLE3 makes the target operator intrinsically faster: both methods' hottest target layer is layer 0, its leading operator is the same Marlin quantized linear kernel, and a matched NCU launch has nearly identical latency and hardware counters.

This is a **single-sample diagnostic case**, not a general performance estimate or confidence interval.

## Case and environment

| Item | Setting |
|---|---|
| GPU | NVIDIA GeForce RTX 4060, 8 GiB, compute capability 8.9 |
| Target | Qwen3-8B-AWQ, vLLM Marlin linear path |
| Drafter | EAGLE3 checkpoint mounted at `/models/eagle3`; runtime loads `LlamaForCausalLMEagle3` |
| Image | `kleinbluecqh/profile-vllm-sd:profile-tools`, local 9.40 GB image |
| Runtime | vLLM 0.32.0, PyTorch 2.13.0+cu130, Nsight Systems 2025.5.1, Nsight Compute 2025.3.1 |
| Input | `instructcoder-valid-465`, same prompt for both runs |
| Decode | Greedy, 48 output tokens, one measured repeat, 8-token warmup, eager mode |
| Compared | AR k=0 vs EAGLE3 k=2, B=1 |

## End-to-end and work decomposition

| Measure | AR | EAGLE3 k=2 | Change |
|---|---:|---:|---:|
| Generation latency | 2.193 s | 1.733 s | 1.27×; 21.0% lower latency |
| Output tokens | 48 | 48 | same |
| Target-forward NVTX calls | 48 | 29 | 39.6% fewer |
| Draft-forward NVTX calls | 0 | 58 | draft work added |
| Target-forward GPU kernel duration sum | 742.6 ms | 552.6 ms | 25.6% lower |
| Draft-forward GPU kernel duration sum | 0 ms | 463.9 ms | added work |
| All GPU kernel duration sum in measured interval | 966.3 ms | 1,266.5 ms | 31.1% higher |

Nsight's scheduler ranges show 47 AR decode steps with `scheduled_tokens=1` and 28 EAGLE3 decode/verify steps with `scheduled_tokens=3`; each run also has one 133-token prefill and one zero-token terminal scheduler event. EAGLE3 emits the same 48 output tokens with fewer sequential target rounds by checking draft candidates with the target model. The output/target-forward ratio is 48/29 = 1.66 for this run; it is not an acceptance-rate metric. The runner's acceptance accumulator is process-local under WSL's spawn model and did not export values.

GPU duration sums add individual kernel durations and are not GPU wall time or a critical-path measurement; kernels can overlap. They should not be added across nested NVTX ranges. The result is consistent with SD trading added draft and wider verification work for fewer serial target forwards.

## Decoder-layer attribution (Nsight Systems)

We used Nsight Systems' built-in `nvtx_gpu_proj_sum` and `nvtx_kern_sum` reports, filtered to the decode-only time window. An earlier raw timestamp-overlap calculation was invalid for asynchronous CUDA work and has been superseded; its old layer 10 / layer 29 conclusions must not be used.

| Method | Highest projected target layer | Projected GPU time | Share of 36 target-layer projections | Layer instances |
|---|---:|---:|---:|---:|
| AR | 0 | 67.887 ms | 3.99% | 47 |
| EAGLE3 k=2 | 0 | 36.525 ms | 4.23% | 28 |

Layer 0 is only the largest of 36 repeated decoder layers; its small share means the target-model work is distributed across the stack, not concentrated in one anomalous layer. Its projected attention and MLP child ranges are 35.853 / 14.792 ms for AR and 17.582 / 9.556 ms for EAGLE3. These are nested projections and are **not additive** with the parent-layer projection.

Within layer 0, the leading kernel family is the AWQ Marlin quantized linear projection. `nvtx_kern_sum` attributes 18.819 ms across 188 Marlin launches in AR, and 11.997 ms across 112 launches in EAGLE3. The MLP child accounts for 14.305 ms / 94 launches in AR and 9.046 ms / 56 launches in EAGLE3. Per-launch averages are about 100.1 µs and 107.1 µs, respectively. These aggregate means are descriptive because token shape varies during verification; they do not establish that the operator is faster under either method.

## Operator counters (Nsight Compute)

NCU collected the full metric set for one matching layer-0 Marlin launch per method. Both launch shapes were grid 24×1×1, block 256×1×1, with 110 registers per thread.

| Metric | AR | EAGLE3 k=2 |
|---|---:|---:|
| Selected launch duration | 56.70 µs | 56.61 µs |
| SM throughput | 24.19% | 24.24% |
| Active warps / peak sustained | 16.66% | 16.66% |
| Tensor HMMA pipe / peak sustained | 7.90% | 7.91% |
| DRAM throughput | 57.85 GB/s | 58.01 GB/s |
| L2 throughput / peak sustained | 37.21% | 37.33% |
| Registers per thread | 110 | 110 |

The selected launches have effectively the same counter profile. On this small B=1 launch, the kernel uses only about one quarter of peak SM throughput and has low tensor-pipe activity. NCU therefore supports the interpretation that EAGLE3's gain comes from reducing the number of serial target rounds, not from changing the target MLP kernel's efficiency. One NCU launch per method is not a method-level latency distribution.

## Synthesis and next experiments

At this operating point, EAGLE3 pays off because it removes 19 target-model calls and lowers target-forward kernel time by about 190 ms, enough to cover the added drafter work. The same Marlin workload remains in both methods, with virtually unchanged NCU counters. The method changes **how many times and with what token width** the target stack runs; it does not make the target layer's operator intrinsically cheaper.

To test when this trade stops paying off, extend the matched case across B=1/2/4/6/8 and k=1/2/4/6/8 with repeated prompts. Record acceptance/proposed tokens, target and draft GPU time, verification width, KV headroom, and end-to-end latency. That separates three possible causes of a loss: fewer accepted candidates, more draft/verification work, or memory pressure.

## Limitations and measurement notes

- One prompt, one repeat, B=1, k=2, 48 output tokens. Treat all values as a case study.
- The capture includes the full vLLM process tree. Nsys built-in NVTX/GPU projection is used for per-layer attribution; raw overlap between CPU NVTX timestamps and asynchronous CUDA kernels is not used.
- Per-step acceptance metrics were not exported because the accumulator is process-local under WSL spawn. Exact acceptance-rate claims are omitted.
- GPU kernel duration sums are sums of kernel instances, not wall time; overlapping streams and nested NVTX ranges prevent interpreting them as additive stage wall times.
- NCU replay perturbs execution. Use Nsys for timing and NCU for hardware counters.
- Eager mode disables CUDA graphs; these diagnostic latencies should not be compared directly with the archived throughput matrix.

## Artifacts

- `ar/ar.nsys-rep`, `ar/ar.sqlite`, `eagle3/eagle3.nsys-rep`, `eagle3/eagle3.sqlite`: full Nsight Systems captures and exports.
- `ncu_ar_layer_0_decode_hot/hot_kernel.ncu-rep` and `ncu_eagle3_layer_0_decode_hot/hot_kernel.ncu-rep`: current matched Nsight Compute reports.
- `measured_summary.csv`, `layer_gpu_breakdown.csv`, `layer_child_gpu_breakdown.csv`, `hot_layer_kernel_breakdown.csv`, `ncu_hot_kernel_selection.csv`, `ncu_hot_kernel_metrics.csv`, `scheduler_step_histogram.csv`, `kernel_time_share.csv`: regenerated derived tables. Kernel-family shares count each CUDA activity instance once, filtered to the decode scheduler-step window.
- `../../scripts/analysis/analyze_nsys.py`: reproducible extraction using Nsys built-in filtered projection reports and SQLite for scheduler windows / launch selection.

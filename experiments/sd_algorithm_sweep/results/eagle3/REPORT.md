# RTX 4060 EAGLE3 expansion matrix: trends and paper comparison

## Executive synthesis

**On this RTX 4060 / Qwen3-8B-AWQ setup, EAGLE3 is useful only when draft width is controlled.** Across both prompt sets, k=1–4 generally improves aggregate output throughput, with k=2 the most robust choice. At B6, k=8 is about 0.89x AR; at B8 it is about 0.8x AR. The key mechanism visible in the stage data is a work trade: larger k spends a growing fraction of each scheduler step drafting, while the verification share shrinks. At high k, the verification share rises with concurrency in both datasets; at low k it changes only modestly. The end-to-end speedup trend therefore cannot be inferred from verification share alone.

This supports a conditional failure story: **EAGLE3 does not fail at one universal batch threshold; it fails when the marginal verified tokens per draft step no longer pay for the added draft work under the current concurrency and prompt mix.** The cross-over is between B4 and B6 for k=8 in both datasets; k=6 is near parity around B6–B8. The small sample and fixed short output cap mean these are matrix-local boundaries, not general deployment thresholds.

## Matrix and validity

- RTX 4060 8 GiB; Qwen3-8B-AWQ target and the local EAGLE3 drafter; greedy decoding.
- InstructCoder and ShareGPT: five fixed unique prompts each.
- Concurrency B=1,2,4,6,8; AR and EAGLE3 k=1,2,4,6,8; five repeats per cell.
- 60/60 cells completed; 300/300 repeat runs present. The 250 SD outputs checked against corresponding AR outputs were token-exact (100%).
- B>5 fills the batch by cycling the fixed five prompts. AR and SD are paired by the same repeat/source IDs. Error bars show repeat standard deviation; n=5.
- Per scheduler step, the analyzer sums explicitly instrumented drafting, target-verification, and sampling/rejection phase durations. `Other = step wall time - those three phases`; negative residuals beyond 0.05 ms are rejected. The report has no Nsight kernel capture in this macro matrix.

## End-to-end results

AR aggregate throughput scales with concurrency: InstructCoder goes from 32.4 tok/s at B1 to 192.9 at B8; ShareGPT from 33.3 to 216.5 tok/s. EAGLE3's speedup against paired AR is not monotonic in k or B:

- **k=2 is the most consistent high performer:** 1.30–1.44x across InstructCoder and 1.28–1.37x across ShareGPT over B1–B8.
- **k=1 is robust but leaves more potential speedup unused:** 1.26–1.38x InstructCoder and 1.15–1.32x ShareGPT.
- **k=4 is useful mostly at low/mid concurrency:** 1.15–1.41x InstructCoder and 1.00–1.35x ShareGPT.
- **k=6 approaches parity at high B:** 0.97x/0.99x at B8; it is around parity at B6 for InstructCoder (1.03x) and only 1.05x for ShareGPT.
- **k=8 crosses below AR at B6:** 0.89x on both datasets, then 0.80x/0.79x at B8.

The absolute throughput still rises with B for AR and SD because more requests are served concurrently; the relevant failure signal is the paired speedup versus AR, not raw throughput alone. The k sweep therefore indicates an interaction: larger B does not make every SD configuration slower, but it removes the headroom that could amortize a long speculative draft.

## What the phase curves say about why

At B1, EAGLE3 k=8 uses 41.4% drafting / 42.5% target verification on InstructCoder and 41.1% / 41.7% on ShareGPT. At B8, drafting falls to 31.6% / 31.3% while verification rises to 56.6% / 53.7%. For k=2, draft share is only about 16–23%, while verification remains about 56–65% across the matrix. Sampling/rejection is small (generally around 1–2%); it is not the dominant limiter in this run.

This pattern is consistent with a hardware-aware interpretation: once the target's batched verification is efficient, adding speculative width increases drafter work and memory traffic. On the 4060, the drafter is a meaningful fraction of the total step cost; at high B the target verification again dominates, and the added draft work is less easily amortized. The timing data supports that mechanism at phase granularity, but it does **not** identify a specific GPU kernel or prove memory-bandwidth saturation. Nsight/kernel-level attribution remains a separate follow-up.

## Memory observations

- Loaded model weights are about 5.71 GiB for AR and 6.45 GiB for EAGLE3 in this run, so EAGLE3 adds about 0.74 GiB of static weight footprint.
- The model-spec KV cost is approximately 144 KiB/token for the target and 148 KiB/token for target plus the EAGLE3 draft model. This theoretical per-token increment is small compared with the static drafter weights.
- Runtime vLLM KV headroom is the more visible capacity effect: AR holds roughly 7.3–7.4k tokens at low/mid B, while EAGLE3 is about 1.7–1.8k tokens for most low-k cells. At B8, EAGLE3 headroom is about 1.1–1.8k tokens depending on k; all tested cells nevertheless completed with the short prompts and capped output length.

Do not read the KV-capacity heatmap as observed allocation per generated token: it is the runtime allocator's available token capacity under the current model load. Conversely, the 144/148 KiB figure is a model-derived per-token KV cost, not a measurement of the allocator's current occupancy. These measurements suggest that static weights dominate EAGLE3's lost KV headroom on this machine, while the small theoretical per-token increment alone does not explain the large capacity reduction.

## Qualitative comparison with the MLSys paper

The paper's Figure 1 shows non-reasoning E2E speedup commonly declining as batch grows; Figure 3 decomposes time into drafting, verification, sampling, and overhead for much larger batches on H100. The RTX 4060 trends agree in several qualitative ways:

1. EAGLE3 gains are workload/configuration dependent and tend to erode at higher concurrency, especially for long drafts.
2. Increasing draft width shifts time from verification toward drafting.
3. Sampling/rejection is a small share compared with drafting and verification.

There are two material differences that should not be papered over:

- Our k=8 drafting share is roughly 31–42%, much larger than the paper's reported EAGLE3 overhead for Qwen3-8B (about 4.9%). These are not the same bucket: this experiment explicitly reports drafter execution under **Drafting**, and defines **Other** as the residual scheduler-step time; the paper groups stages according to its own instrumentation. The Figure 3 “overhead” is therefore not directly interchangeable with our “Other”.
- Our residual Other is about 11–23%, also above the paper's small overhead. This likely reflects a wider boundary (scheduler/runtime and uninstrumented gaps included), but this explanation is an inference, not proven by the current data. It requires timer-boundary calibration before any quantitative cross-paper claim.

The paper's H100 results cannot isolate a hardware effect from differences in batch range (up to 512 versus our 8), model/runtime, drafter, prompt/output distribution, quantization, and timing boundary. Thus the safe conclusion is **qualitative agreement in the direction of the trade-off, with a measurement-boundary mismatch in phase percentages**—not that the 4060 has a specific overhead penalty versus H100.

## Most valuable next experiments

1. **Calibrate phase accounting:** instrument scheduler-step boundaries and NVTX ranges around drafting, target verification, sampling/rejection, scheduler/runtime, and GPU synchronization; check whether the four buckets sum to wall time and compare the same bucket definitions with Figure 3.
2. **Explain the k/B crossover:** add acceptance length and accepted tokens per verifier pass alongside draft time per proposed token; test whether k=6/8 loses because acceptance saturates, drafter time grows, or both.
3. **Separate memory from compute:** collect peak allocated/reserved KV and per-step GPU utilization/bandwidth for B4/B6/B8, k2/k6/k8; current capacity numbers are allocator headroom, not actual KV traffic.
4. **Robustness:** increase prompt count and output length after this matrix, especially for the B4–B8, k4–k8 crossover cells. The current five-prompt/48-token design is a focused screening matrix.

## Figures

### Per-step composition at fixed concurrency

**time share concurrency InstructCoder b1**

![time share concurrency InstructCoder b1](figures/time_share_concurrency_instructcoder_b1.png)

**time share concurrency InstructCoder b2**

![time share concurrency InstructCoder b2](figures/time_share_concurrency_instructcoder_b2.png)

**time share concurrency InstructCoder b4**

![time share concurrency InstructCoder b4](figures/time_share_concurrency_instructcoder_b4.png)

**time share concurrency InstructCoder b6**

![time share concurrency InstructCoder b6](figures/time_share_concurrency_instructcoder_b6.png)

**time share concurrency InstructCoder b8**

![time share concurrency InstructCoder b8](figures/time_share_concurrency_instructcoder_b8.png)

**time share concurrency ShareGPT b1**

![time share concurrency ShareGPT b1](figures/time_share_concurrency_sharegpt_b1.png)

**time share concurrency ShareGPT b2**

![time share concurrency ShareGPT b2](figures/time_share_concurrency_sharegpt_b2.png)

**time share concurrency ShareGPT b4**

![time share concurrency ShareGPT b4](figures/time_share_concurrency_sharegpt_b4.png)

**time share concurrency ShareGPT b6**

![time share concurrency ShareGPT b6](figures/time_share_concurrency_sharegpt_b6.png)

**time share concurrency ShareGPT b8**

![time share concurrency ShareGPT b8](figures/time_share_concurrency_sharegpt_b8.png)

### Per-step composition at fixed draft width

**time share k InstructCoder k1**

![time share k InstructCoder k1](figures/time_share_k_instructcoder_k1.png)

**time share k InstructCoder k2**

![time share k InstructCoder k2](figures/time_share_k_instructcoder_k2.png)

**time share k InstructCoder k4**

![time share k InstructCoder k4](figures/time_share_k_instructcoder_k4.png)

**time share k InstructCoder k6**

![time share k InstructCoder k6](figures/time_share_k_instructcoder_k6.png)

**time share k InstructCoder k8**

![time share k InstructCoder k8](figures/time_share_k_instructcoder_k8.png)

**time share k ShareGPT k1**

![time share k ShareGPT k1](figures/time_share_k_sharegpt_k1.png)

**time share k ShareGPT k2**

![time share k ShareGPT k2](figures/time_share_k_sharegpt_k2.png)

**time share k ShareGPT k4**

![time share k ShareGPT k4](figures/time_share_k_sharegpt_k4.png)

**time share k ShareGPT k6**

![time share k ShareGPT k6](figures/time_share_k_sharegpt_k6.png)

**time share k ShareGPT k8**

![time share k ShareGPT k8](figures/time_share_k_sharegpt_k8.png)

### Absolute stage time

**stage time concurrency InstructCoder**

![stage time concurrency InstructCoder](figures/stage_time_concurrency_instructcoder.png)

**stage time concurrency ShareGPT**

![stage time concurrency ShareGPT](figures/stage_time_concurrency_sharegpt.png)

### End-to-end performance

**e2e throughput vs concurrency**

![e2e throughput vs concurrency](figures/e2e_throughput_vs_concurrency.png)

**e2e speedup vs ar**

![e2e speedup vs ar](figures/e2e_speedup_vs_ar.png)

**e2e latency vs concurrency**

![e2e latency vs concurrency](figures/e2e_latency_vs_concurrency.png)

**latency speedup vs ar**

![latency speedup vs ar](figures/latency_speedup_vs_ar.png)

**eagle3 throughput vs k InstructCoder**

![eagle3 throughput vs k InstructCoder](figures/eagle3_throughput_vs_k_instructcoder.png)

**eagle3 throughput vs k ShareGPT**

![eagle3 throughput vs k ShareGPT](figures/eagle3_throughput_vs_k_sharegpt.png)

**eagle3 speedup vs k InstructCoder**

![eagle3 speedup vs k InstructCoder](figures/eagle3_speedup_vs_k_instructcoder.png)

**eagle3 speedup vs k ShareGPT**

![eagle3 speedup vs k ShareGPT](figures/eagle3_speedup_vs_k_sharegpt.png)

### Memory

**static memory by method**

![static memory by method](figures/static_memory_by_method.png)

**runtime kv memory InstructCoder**

![runtime kv memory InstructCoder](figures/runtime_kv_memory_instructcoder.png)

**runtime kv memory ShareGPT**

![runtime kv memory ShareGPT](figures/runtime_kv_memory_sharegpt.png)

**kv per token cost**

![kv per token cost](figures/kv_per_token_cost.png)

### Acceptance

**acceptance by position**

![acceptance by position](figures/acceptance_by_position.png)

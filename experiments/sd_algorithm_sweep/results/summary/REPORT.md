# AR / EAGLE3 / Ngram: unified sweep results

## Main finding

Across the matched five-prompt InstructCoder and ShareGPT sweeps, **EAGLE3 is the stronger overall method in this tested setup, especially at k=2; Ngram is lighter on memory and draft computation, but its gains are smaller and more prompt-sensitive. Both methods can lose to AR when k is too large at high concurrency.** The crossover depends on proposal quality and method cost, rather than concurrency alone.

This report is the primary cross-method entry point. The complete joined per-cell table is [`algorithm_comparison.csv`](algorithm_comparison.csv). It compares EAGLE3 and Ngram at every dataset × concurrency × k cell, with each method's speedup calculated against its own paired AR runs. Algorithm-specific timing, acceptance, correctness, and memory details remain in the linked method reports.

## Experimental scope and comparability

- RTX 4060 8 GiB, Qwen3-8B-AWQ, vLLM 0.32.0, greedy decoding; five fixed prompts per dataset, B=1/2/4/6/8, k=1/2/4/6/8, five repeats, up to 48 output tokens.
- AR and each SD method use matching prompts and repeat IDs within that method's paired matrix. For B>5, the five prompts cycle to fill the batch.
- Each matrix completed 60/60 cells and 300/300 runs; 250/250 SD output checks matched the paired AR token sequence.
- The table retains separate AR throughput columns for the EAGLE3 and Ngram paired matrices. Small differences between these AR values reflect separate run batches; compare each SD speedup to its own AR baseline. Do not interpret cross-matrix absolute throughput as a perfectly simultaneous head-to-head run.
- Stage timing uses the instrumented scheduler-step wall time and the same four named buckets. It is phase-level instrumentation, not a Nsight kernel-time breakdown. The separate layer/kernel case study is in [`../qwen3_layer_kernel_profile/results/RESULTS.md`](../../../qwen3_layer_kernel_profile/results/RESULTS.md).

## Which method wins against AR?

Best measured throughput speedup over the paired AR baseline, selecting k independently at each B:

| Dataset | B | EAGLE3 best | Ngram best |
|---|---:|---:|---:|
| InstructCoder | 1 | k2 · 1.44× | k8 · 1.25× |
| InstructCoder | 2 | k2 · 1.43× | k6 · 1.25× |
| InstructCoder | 4 | k2 · 1.44× | k1 · 1.15× |
| InstructCoder | 6 | k2 · 1.33× | k2 · 1.06× |
| InstructCoder | 8 | k2 · 1.30× | k1 · 1.05× |
| ShareGPT | 1 | k1 · 1.29× | k4 · 1.12× |
| ShareGPT | 2 | k2 · 1.35× | k2 · 1.13× |
| ShareGPT | 4 | k2 · 1.30× | k6 · 1.22× |
| ShareGPT | 6 | k2 · 1.37× | k1 · 1.09× |
| ShareGPT | 8 | k2 · 1.35× | k1 · 1.06× |

In these 10 dataset/concurrency comparisons, EAGLE3's best measured k exceeds Ngram's best measured k. This is a **best-of-tested-grid** comparison, not a claim that EAGLE3 wins for every k or workload. EAGLE3 k2 is especially stable: 1.30–1.44× on InstructCoder and 1.28–1.37× on ShareGPT across B1–B8.

The long-draft failure is shared by both methods, but its severity differs:

| Dataset, B | EAGLE3 k8 / AR | Ngram k8 / AR | Interpretation |
|---|---:|---:|---|
| InstructCoder, B6 | 0.89× | 0.88× | Both are slower than AR |
| InstructCoder, B8 | 0.80× | 0.70× | Ngram loses more at k8 here |
| ShareGPT, B6 | 0.89× | 0.87× | Both are slower than AR |
| ShareGPT, B8 | 0.79× | 0.67× | Ngram loses more at k8 here |

At B8, EAGLE3 k2 remains 1.30×/1.35×, while Ngram's best k is only 1.05×/1.06×. Thus the headline is not “SD fails at high concurrency”: **the tested short/mid-width EAGLE3 configuration continues to win, while long drafts become uneconomic; Ngram's best high-B gain is small and workload-dependent.**

![EAGLE3 speedup versus paired AR](../eagle3/figures/e2e_speedup_vs_ar.png)

![Ngram speedup versus paired AR](../ngram/figures/ngram_speedup_vs_concurrency.png)

## Why the methods differ

### EAGLE3: stronger gains, with drafter compute and memory cost

At InstructCoder B8, increasing EAGLE3 from k2 to k8 raises mean decode-only step time from **36.17 ms to 70.34 ms (+94.5%)**. Drafting rises **6.10 → 23.97 ms (+293%)**, target verification rises **22.64 → 38.22 ms (+68.8%)**, while sampling/rejection changes **0.59 → 0.67 ms**. Over the same change, proposed-token acceptance falls **43.1% → 13.2%**, and throughput speedup flips **1.30× → 0.80×**. The extra draft width costs substantially more but does not return enough accepted progress.

EAGLE3 also loads drafter weights: about **6.45 GiB** total loaded weights versus **5.71 GiB** for AR, reducing reported KV capacity from roughly **7.3–7.4k tokens to 1.7–1.8k** in this run. That is a capacity constraint for larger batches/contexts; the short-context sweep cells completed, so this does not mean the measured k8 slowdown was an OOM event.

### Ngram: little draft compute, but verification can be wasted

Ngram has no separate learned drafter checkpoint, so loaded target weights remain about **5.71 GiB**, with substantially more KV headroom than EAGLE3. At B8, its drafting share is only about **0.3–0.4%**, while verification is about **73–82%** of step time. Increasing k2→k8 raises mean B8 step time about **36%** on InstructCoder and **55%** on ShareGPT; pooled accepted-proposal-position rates fall from **7.7%→2.5%** and **3.4%→1.0%**, respectively. Lookup itself is cheap, but weak matches still send candidate tokens through target verification.

These acceptance percentages count accepted proposed positions, not the fraction of all output tokens produced speculatively. They help diagnose proposal yield but should not be read as a direct throughput formula.

![EAGLE3 stage-time trend](../eagle3/figures/stage_time_concurrency_instructcoder.png)

![Ngram stage composition at B8](../ngram/figures/ngram_time_share_instructcoder_b8.png)

## Bottleneck and interpretation

The macro sweep points to **target verification as the dominant measured phase**, especially for Ngram, while EAGLE3 adds a substantial learned-drafter cost as k grows. Sampling/rejection is small in both. For Ngram, the adverse B8 k8 result is consistent with more low-yield candidates consuming verification work; for EAGLE3, the k2→k8 comparison directly shows both drafting and verification time increasing while acceptance falls.

The Nsight kernel case study provides a lower-level explanation for a different, explicitly scoped profile workload: target-model dense matrix kernels dominate cumulative GPU kernel duration, while n-gram lookup/rejection kernels are tiny. It supports the broad “target work is the expensive resource” interpretation, but its kernel percentages should not be treated as direct attribution for every cell in this sweep. See the [layer/kernel report](../../../qwen3_layer_kernel_profile/results/RESULTS.md).

## Reproducibility and detailed reports

- [EAGLE3 complete matrix narrative](../eagle3/COMPLETE_RESULTS.md) and [EAGLE3 detailed trends/figures](../eagle3/REPORT.md)
- [Ngram detailed matrix report/figures](../ngram/REPORT.md)
- [Joined per-cell comparison CSV](algorithm_comparison.csv)
- [Reproduce archived EAGLE3 tables and figures](../../scripts/reproduce-archived-results.sh); it uses [`../eagle3/evidence.zip`](../eagle3/evidence.zip). Ngram analysis can be regenerated with [`analyze-ngram-results.sh`](../../scripts/analyze-ngram-results.sh).


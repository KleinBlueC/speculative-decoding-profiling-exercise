# RTX 4060 Ngram profiling: complete matrix results

## Executive result

The complete paired matrix finished on the local RTX 4060 with **60/60 configurations, 300/300 measured runs, and 250/250 Ngram outputs token-exact against paired AR**. No cells failed. Ngram helps at low and medium concurrency, but the gain is workload-sensitive and disappears at high concurrency with longer drafts. At B8, k=8 reaches 0.70× AR throughput on InstructCoder and 0.67× on ShareGPT. Unlike EAGLE3, there is no single Ngram k that wins consistently across both datasets and all concurrency values.

This is a workload result for vLLM `ngram_gpu` using exact 5-prompt traces, greedy decoding, 48-token outputs, and a fixed prompt lookup window (min 2, max 4). It does not establish a universal Ngram limit for arbitrary traffic.

## Experimental setup and validity

- RTX 4060 8 GiB; target Qwen3-8B-AWQ; vLLM 0.32.0; PyTorch 2.13.0+cu130; greedy decoding.
- InstructCoder and ShareGPT each use the same five fixed prompts as the EAGLE3 experiment.
- B = 1/2/4/6/8; paired AR and Ngram `ngram_gpu` with requested k = 1/2/4/6/8; five measured repeats per cell. For B>5, prompts cycle to fill the batch.
- vLLM speculative config: `method=ngram_gpu`, `prompt_lookup_min=2`, `prompt_lookup_max=4`, and `num_speculative_tokens=k`.
- Stage timing records Drafting, target Verification, Sampling/rejection and residual Other per scheduler event. Decode-step means and shares exclude prefill/admission and terminal events (`new_requests=0`, `scheduled_tokens>0`); the raw per-step CSV retains all events. `Other` is the uninstrumented residual; this run has no Nsight kernel capture.
- `matrix_status.json` confirms 60 completed cells, 300 repeat runs, and 250/250 token-exact Ngram/AR comparisons. The smoke run is retained separately under `smoke/` and excluded from the 60-cell full matrix summary.

## When Ngram pays off

Each cell below reports Ngram throughput divided by the same dataset/B AR throughput. Values above 1 are faster than AR.

### InstructCoder speedup

| B | k=1 | k=2 | k=4 | k=6 | k=8 | AR tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.11× | 1.22× | 1.20× | 1.20× | 1.25× | 32.2 |
| 2 | 1.17× | 1.21× | 1.21× | 1.25× | 1.21× | 59.1 |
| 4 | 1.15× | 1.09× | 1.06× | 1.12× | 1.07× | 103.4 |
| 6 | 1.00× | 1.06× | 1.04× | 0.99× | 0.88× | 152.8 |
| 8 | 1.05× | 0.95× | 0.95× | 0.84× | 0.70× | 198.1 |

### ShareGPT speedup

| B | k=1 | k=2 | k=4 | k=6 | k=8 | AR tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.05× | 1.05× | 1.12× | 1.01× | 1.11× | 32.7 |
| 2 | 1.10× | 1.13× | 1.07× | 1.11× | 1.05× | 61.5 |
| 4 | 1.19× | 1.15× | 1.12× | 1.22× | 1.07× | 107.1 |
| 6 | 1.09× | 1.07× | 1.06× | 0.99× | 0.87× | 173.4 |
| 8 | 1.06× | 1.03× | 0.94× | 0.75× | 0.67× | 235.8 |

The crossover is gradual: at B1/B2, every tested k is at or above AR in both datasets. At B6, k=6 is at parity and k=8 is 0.87–0.88×. By B8, k=6/8 are below AR in both datasets; k=2 remains slightly beneficial on ShareGPT (1.03×) but not InstructCoder (0.95×). Ngram's B8 outcome is therefore more sensitive to both prompt distribution and k than EAGLE3's best k=2 result.

![Ngram throughput by concurrency](figures/ngram_throughput_vs_concurrency.png)

![Ngram speedup by concurrency](figures/ngram_speedup_vs_concurrency.png)

![Ngram speedup by k and concurrency](figures/ngram_speedup_vs_k.png)

## Why the long-draft/high-B cases lose

At B8, Ngram drafting is a small part of measured decode-step wall time (about 0.3–0.5%). The larger limit is verification: roughly 74–83% of each step. Since Ngram proposes matches from existing prompt/generated text rather than running a learned draft model, its main cost is not drafter-weight compute; benefit depends on whether the lookup finds a sufficiently long matching continuation that survives target verification.

| B8 | Dataset | Speedup k2 | Speedup k8 | k2 verify share | k8 verify share | k2 mean step | k8 mean step |
|---|---|---:|---:|---:|---:|---:|---:|
|  | InstructCoder | 0.95× | 0.70× | 74.8% | 82.8% | 32.32 ms | 48.47 ms |
|  | ShareGPT | 1.03× | 0.67× | 74.4% | 83.3% | 29.23 ms | 47.53 ms |

As k grows at B8, verification remains dominant and its share rises by about 8 percentage points. Decode-only step time increases by about 50% (InstructCoder) and 63% (ShareGPT) from k2 to k8, while throughput speedup drops. This is consistent with more candidate tokens being sent through target verification without enough accepted tokens to amortize the extra work. The lower draft-time fraction is expected for this lookup-based method and should not be compared directly with EAGLE3's learned drafter forward time.

Ngram acceptance pooled across concurrency/repeats also falls as requested k increases:

| Dataset | k=2 | k=4 | k=8 |
|---|---:|---:|---:|
| InstructCoder | 7.7% | 4.4% | 2.5% |
| ShareGPT | 3.4% | 1.8% | 1.0% |

These percentages are accepted proposed positions from the recorded spec metrics, not the fraction of completed output tokens produced speculatively. The prompt sets differ substantially: InstructCoder has the higher measured Ngram acceptance, while ShareGPT has a slightly better B8 k2 throughput ratio. That difference cautions against explaining throughput with acceptance rate alone; step costs and scheduler behavior also matter.

![Per-step composition at B8](figures/ngram_time_share_instructcoder_b8.png)

![InstructCoder acceptance by draft position](figures/ngram_acceptance_instructcoder.png)

## Memory

The Ngram path adds no separate drafter checkpoint. Across the matrix, target weight loading is 5.71 GiB, comparable to AR; runtime KV capacity is generally about 6.0–7.2k tokens in this run. This is substantially more headroom than EAGLE3's 1.7–1.8k tokens with the same target, because EAGLE3 loads its additional learned drafter weights. Capacity varies with run initialization and allocator state, so interpret it as vLLM-reported cache capacity rather than observed per-request KV occupancy.

## Comparison with EAGLE3 on the same matrix

- EAGLE3 k=2 delivered 1.30–1.44× on InstructCoder and 1.28–1.37× on ShareGPT across B1–B8. Ngram's best low/mid-B cells are generally smaller, and at B8 no Ngram k dominates both datasets.
- At B8, Ngram k8 falls to 0.70×/0.67×; EAGLE3 k8 is 0.80×/0.79×. Both long-draft settings lose, but their bottlenecks differ: EAGLE3 pays meaningful learned-drafter compute and static memory; Ngram pays little drafting time but its candidates still incur target verification and often have low acceptance.
- Ngram has much more KV headroom because it does not load draft weights. This is a capacity advantage, not proof of a throughput advantage.

The comparison is controlled for prompts, output length, concurrency, repeats and target model. It remains specific to these two small prompt sets and the configured Ngram lookup window.

## Complete artifacts and rerun

`cell_summary.csv`, `run_summary.csv`, `per_step_timing.csv`, `acceptance_by_position.csv`, `correctness_vs_ar.csv`, `matrix_manifest.csv`, and `matrix_status.json` hold analyzed results. Ngram raw runs are under `runs/{dataset}/b{B}/ngram_gpu_k{k}`. The paired AR reference runs are stored separately under `../ar/runs/ngram_reference/`. The smoke run is under `runs/smoke/`. Fifteen PNGs are included under `figures/`.

The same matrix can be rerun with the command in the repository [README](../../../../README.md#full-matrix). GPU timings can vary by driver, device state and runtime; the archived exact measurements are preserved here for analysis and audit.

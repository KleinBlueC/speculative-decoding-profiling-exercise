# Architecture follow-up: fixed-prompt batch scaling

This follow-up holds the ShareGPT prompt IDs and generation limits fixed while varying batch size. It compares AR, EAGLE3 K=1/4/8, and Ngram K=1/4/8 at B=1/2/4/8, recording end-to-end throughput, phase timing, scheduler-step timing, and speculative proposal/acceptance counts.

## Confirmatory run

The current plan is `../inputs/plans/batch_scaling_confirmatory_plan.json`. It uses five measured repeats per cell, nested prefixes from the same eight L0 prompt IDs, max model length 512, max output 128 tokens, max batched tokens 128, and GPU memory utilization 0.84 for every method and batch size. EOS is ignored so each request produces exactly 128 tokens. This shortened workload is a controlled scaling diagnostic; do not compare its absolute throughput directly with the longer L0 workload.

Run it from the repository root:

```bash
ARCH_FOLLOWUP_PLAN_NAME=batch_scaling_confirmatory_plan.json \
  bash experiments/hierarchical_profile/workflows/architecture_followups/run_batch_scaling_docker.sh
```

The wrapper runs the cells, creates repeat-level and summary CSVs, then verifies each raw JSON, hook sidecar, source ID, batch count, output length, and runtime limit. Results are under `../results/architecture_followups/batch_scaling/`.

## Exploratory run

The earlier two-repeat diagnostic, including its logs, plan, and setting-variation audit, is archived under `../../../backups/legacy_experiments/architecture_followups_batch_scaling_v1/`. It began at 0.86 utilization and one EAGLE3 B=1 case needed a memory-aware retry at a lower setting. The current five-repeat result uses one consistent setting throughout.

## Architecture observations

The confirmatory results show a clear interaction between batch size and speculative width. Ngram K=1 remains slightly faster than paired AR through B=8, while Ngram K=8 drops below AR at B=4 and reaches roughly 0.67x at B=8. Its measured draft phase stays around 17–19 ms, but target-verification time and scheduler-step latency rise sharply for K=8 at B=8. This points to the target model's verification work, rather than n-gram lookup, as the dominant cost in that case.

EAGLE3 benefits at small batches for K=1/4, but its paired speedup falls below AR at B=8 and worsens with K: the five-repeat mean paired ratios are about 0.85x, 0.75x, and 0.54x for K=1/4/8. Larger K also lowers the accepted/proposed fraction and lengthens the measured steps, consistent with the extra drafting and verification work outweighing accepted-token savings at high concurrency.

These are workload-specific phase/timing results on the RTX 4060 8 GiB setup. They do not identify an HBM- or compute-bound kernel on their own; use the L2 Nsight Systems capture and L3/L4 kernel analyses for launch-level hardware evidence, and avoid translating projected layer/family attribution into isolated kernel speedups.

# Fine-Grained Profile Matrix Results

All generated summaries are derived from the raw per-repeat JSON and Nsys exports in this directory.
The 30-prompt Sweep is the end-to-end dataset; this profile matrix uses the planned fixed InstructCoder prefix per B, with five repeats per cell.
Nsys and NCU are diagnostic captures and are not used as uninstrumented latency measurements.

## Completion

- Benchmark cells: 12/12; raw repeats: 60.
- Step-instrumentation cells: 12/12; measured repeat rows: 60.
- Phase-timing cells: 12/12; decode-step events: 2119.
- Nsys cases with correlated target-layer projections: 6/6.
- Memory-configuration log records: 12/12.

## Benchmark throughput

The primary comparison uses median per-repeat batch throughput. EAGLE3 shows large first-repeat transients even after warmup, so means are not representative; mean and standard deviation remain in the CSV for audit.

| B | AR median tok/s | EAGLE3 k2 median tok/s | k2 speedup | EAGLE3 k8 median tok/s | k8 speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 38.60 | 60.17 | 1.559× | 42.06 | 1.090× |
| 4 | 135.16 | 176.49 | 1.306× | 113.51 | 0.840× |
| 6 | 182.05 | 239.93 | 1.318× | 143.80 | 0.790× |
| 8 | 242.64 | 287.70 | 1.186× | 105.52 | 0.435× |

## Stage timing

Decode-only step events use `new_requests == 0` and `scheduled_tokens > 0`; prefill/mixed events remain in the raw JSON.
Per-phase timing uses synchronized host wall time and includes instrumentation overhead. Use for decomposition, not as the benchmark latency. Benchmark and phase matrices are distinct runs; phase timing does not decompose each benchmark repeat.
See `phase_phase_summary.csv`, `step_phase_summary.csv`, and `acceptance_summary.csv`.

## GPU layer/kernel attribution

Nsight Systems projects CUDA kernels onto NVTX layer ranges. Layer, attention, and MLP projections are nested; do not sum child and parent totals.
See `nsys_layer_kernel_summary.csv` and each case's `.nsys-rep`/SQLite export.

## Memory and NCU

`memory_summary.csv` reports vLLM model-loading memory and configured KV-cache capacity from the benchmark startup logs.
NCU profile reports are collected for selected Marlin and FlashAttention shapes; NCU replay perturbs wall time and is used only for kernel counters.

# Execution and profiling mode map

`run_cell.py` is the shared workload executor. It builds the vLLM instance, runs prompts, and writes workload outputs. It does not launch Nsight Systems or Nsight Compute itself: a level runner invokes `run_cell.py` directly or places `nsys profile` / `ncu` around it.

## Level to execution mapping

| Experiment view | Runner or source | `PROFILE_LEVEL` / `PROFILE_RUN_MODE` | External collector | Purpose |
|---|---|---|---|---|
| L0 normal matrix | `runners/L0_end_to_end/run_matrix.sh` | `L0` / `benchmark` | none | End-to-end latency, throughput, memory and output comparison |
| L0 Nsight option | same matrix runner | `L0` / `nsys` | Nsight Systems | CUDA/NVTX timeline for the selected matrix run |
| L1_1 and L1_2 shared run | `runners/L1_scheduler_step/L1_1_phase_timing/run_selected_phase.py` | `L1` / `phase` | none | Scheduler-step phase timings and speculative request/token outcome sidecars; L1_1 and L1_2 are parallel analyses of the same run |
| L2 layerwise GPU attribution | `runners/L2_layerwise/run_selected_nsys.py` | `L2` / `nsys_layers` | Nsight Systems | NVTX ranges around target/draft layers correlated with CUDA activities |
| L3_1 kernel families | `analysis/L3_kernel_level/L3_1_kernel_family/analyze_kernel_families.py` | no run-cell mode | reads L2 NSYS export | Group and inspect kernel launch records |
| L3_2 hot launch selection | `analysis/L3_kernel_level/L3_2_hot_kernel_selection/select_hot_kernels.py` | no run-cell mode | reads L2 capture and L0 selection | Select a kernel signature and launch ordinal for L4 |
| L4 hardware counters | `runners/L4_ncu/run_selected_ncu.py` | `L4` / `ncu` | Nsight Compute | Replay the selected workload and collect counters for the selected launch |
| Architecture batch follow-up | `workflows/architecture_followups/run_batch_scaling.py` | `L1_followup` / `phase` | none | Same phase-timing instrumentation for a controlled follow-up workload |

The `runners/` directory collects data, `analysis/` transforms or audits it, `plots/` renders figures, and `workflows/` sequences multi-stage experiments. L3 is analysis over L2/L0 artifacts; it does not start another model run.

## Exact hook mapping

| Mode | Python hooks actually installed | NVTX source |
|---|---|---|
| benchmark | None; stage_hooks.py is not imported | None |
| nsys | GPUModelRunner.execute_model/sample and speculator methods are wrapped by stage_hooks.py; phase timers and request metrics are off | run_cell.py measured-generation range plus broad stage ranges from stage_hooks.py |
| phase | Same wrappers; synchronized time.perf_counter phase timing and per-request speculative metrics are enabled | Same run/step/forward/proposal/sampling ranges; layer ranges are off |
| nsys_layers | Same as phase, plus PyTorch forward pre/post hooks on target and draft transformer layers | Stage ranges and per-layer ranges are correlated with CUDA activity by NSYS |
| ncu | stage_hooks.py is not imported | run_cell.py measured-generation range and vLLM layerwise tracing; NCU captures the selected kernel launch |

For phase, and additionally for nsys_layers, the concrete monkey patches are GPUModelRunner.execute_model -> _profiled_execute, GPUModelRunner.sample -> _profiled_sample, NgramGPUSpeculator.propose -> _profiled_ngram_propose, TargetDependentARSpeculator.propose -> _profiled_target_dependent_propose, and DraftModelSpeculator.compute_draft_logits -> _profiled_draft_logits. L1_1 consumes their scheduler-step phase times; L1_2 consumes speculative outcome records emitted from sample(); L2 consumes the NVTX ranges in the NSYS capture.

The level runners repeat this map in a short PROFILE MAP comment beside their environment setup. At startup, run_cell.py prints PROFILE_MAP=...; every per-repeat result JSON stores the same mapping and the effective values of all six PROFILE_* instrumentation switches. This exposes inherited environment overrides instead of hiding them.

## Mode presets

`profiling_core/config/profile_modes.json` is the single source for instrumentation defaults:

| Mode | Collector | Stage hooks | Speculative metrics and step timing | NVTX | Layer NVTX | Timing markers |
|---|---|---:|---:|---:|---:|---:|
| `benchmark` | none | off | off | off | off | off |
| `nsys` | `nsys` | on | off | on | off | on |
| `phase` | none | on | on | on | off | on |
| `nsys_layers` | `nsys` | on | on | on | on | on |
| `ncu` | `ncu` | off | off | on | on | on |

The runners set `PROFILE_LEVEL`, `PROFILE_RUN_MODE`, and `PROFILE_CAPTURE_TOOL`; `run_cell.py` loads the preset before importing vLLM or `stage_hooks.py`. Preset flags are defaults (`os.environ.setdefault`), so an explicitly inherited `PROFILE_*` environment setting can override an instrumentation flag. The level/mode pair and declared collector are validated to catch mismatched runner configuration.

`PROFILE_RUN_MODE` selects in-process instrumentation. `PROFILE_CAPTURE_TOOL` records which external collector is expected; it does not launch that program. For example, the L2 runner owns the `nsys profile ... python run_cell.py` command, while the mode preset turns on layer NVTX ranges inside that Python process.

Each `run_cell` result records the level, mode, collector, and relevant effective vLLM settings (including eager execution, chunked prefill, and layerwise NVTX) in its runtime metadata. The runner also records its command logs and external profiler outputs in the level's results directory.

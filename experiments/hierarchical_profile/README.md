# Hierarchical profiling workflow

This experiment connects user-visible latency and throughput to the GPU launches beneath it. Its hierarchy is L0–L4. L1 groups two parallel scheduler-step views from the same instrumented run; L3 groups two parallel kernel-level analyses from the L2 Nsight Systems captures. Plans, prompt traces, runtime metadata, scripts, and results live in this directory.

## Levels and handoffs

| Level | What is measured | Data handoff |
|---|---|---|
| L0 | Paired AR/EAGLE3/Ngram end-to-end matrix on two 30-prompt traces | Select best/worst cases and exact prompt IDs for downstream levels |
| L1 | Scheduler-step-level statistics from one shared instrumented run | Splits into parallel L1_1 and L1_2 views |
| L1_1 | Synchronized host-wall time for drafting, target verification, sampling/rejection, and residual overhead | Shared scheduler-step key joins to L1_2 |
| L1_2 | Per-request proposed/accepted/rejected/sampled tokens and progress by scheduler step | Together with L1_1 explains timing and speculative outcomes |
| L2 | Nsight Systems CUDA timeline with NVTX layer ranges on the selected L0 cases | Supplies layer and kernel activity data to L3 |
| L3 | Kernel-level analysis derived from the same L2 captures | Splits into parallel L3_1 and L3_2 views |
| L3_1 | Kernel-family totals and per-launch records | Describes workload composition by kernel family/signature |
| L3_2 | Hot kernel signature and launch selection, paired to AR where possible | Supplies exact selection records to L4 |
| L4 | Nsight Compute metrics for L3_2-selected launches | Describes hardware behavior for selected kernels |

L0 is the reused baseline: ShareGPT and InstructCoder, B=1/2/4/6/8, K=1/2/4/6/8, five repeats, and paired AR references. The selected L0 cells feed the shared L1 run and the separate L2 Nsight Systems captures. L1_1 and L1_2 are parallel views of the shared run, not successive timing refinements. L3_1 and L3_2 are parallel analyses of L2 captures; L3_2 also uses the L0 case and prompt-pair metadata. The L0–L4 selection and provenance are recorded in `inputs/plans/hierarchical_profile_plan.json`; the original L0 matrix plan is `inputs/plans/l0_matrix_plan.json`.

## Directory map

- `inputs/prompt_traces/`: fixed ShareGPT and InstructCoder JSONL traces.
- `inputs/plans/`: L0, hierarchy, and follow-up experiment configurations.
- `inputs/environment/`: model and container provenance metadata.
- `runners/`: workload launchers, separated by profiling level.
- `analysis/`: data processing and audits, separated from collection.
- `plots/`: visualization scripts, separated from analysis and collection.
- `workflows/`: end-to-end Docker orchestration and follow-up experiment launchers.
- `profiling_core/runtime/run_cell.py`: shared workload executor; its mode defaults live in `profiling_core/config/profile_modes.json`.
- `profiling_core/hooks/stage_hooks.py`: shared runtime instrumentation used by `run_cell.py`.
- `results/L0_end_to_end/` … `results/L4_ncu/`: canonical baseline and hierarchy outputs.
- `results/architecture_followups/`: the latest fixed-prompt architecture confirmation run.
- `architecture_followups/README.md`: follow-up experiment instructions.
- `docs/EXECUTION_AND_PROFILE_MODES.md`: exact mapping from a level/runner to `run_cell` instrumentation and external profiler.
- `analysis/audit_results.py`: cross-level integrity audit for the L0–L4 chain.

## Run the hierarchy

From the repository root in WSL/Linux:

```bash
bash experiments/hierarchical_profile/workflows/run_hierarchy_docker.sh
```

The wrapper mounts the local target model, EAGLE3 drafter, input traces, scripts, and shared profiling core into the existing profile-tools image. It reuses the L0 matrix and runs L1_1/L1_2, L2, L3_1/L3_2, then L4. Override model locations using `PROFILE_TARGET_MODEL_DIR` and `PROFILE_EAGLE3_DRAFTER_DIR`. Results are written under `results/`; each downstream level checks its required upstream artifacts before continuing.

## Additional architecture experiment

The fixed-prompt batch-scaling study reuses nested prefixes from one ShareGPT prompt batch across B=1/2/4/8, and compares AR, EAGLE3 K=1/4/8, and Ngram K=1/4/8. Its confirmatory plan fixes max model length to 512, output length to 128 tokens, max batched tokens to 128, and GPU memory utilization to 0.84, with five repeats per case. This intentionally shortened workload makes a controlled scaling diagnostic; its absolute throughput should not be compared directly to L0's longer production-shaped generation settings.

Run it with:

```bash
ARCH_FOLLOWUP_PLAN_NAME=batch_scaling_confirmatory_plan.json \
  bash experiments/hierarchical_profile/workflows/architecture_followups/run_batch_scaling_docker.sh
```

The wrapper runs, analyzes, and audits all cases. Raw cell outputs and repeat-level/summary CSVs are retained under `results/architecture_followups/batch_scaling/`.

## EAGLE-3 B2 K2 versus B8 K8

Run the B2 K2 comparison from the repository root:

~~~bash
bash experiments/hierarchical_profile/workflows/run_eagle3_b2_k2_docker.sh
~~~

The comparison reuses the five-repeat L0 matrix. It selects the L0 repeat closest to the median paired throughput ratio on each dataset, and reruns the same two prompts under EAGLE-3 and AR for L1–L4. L1 uses three repeats, L2 captures one CUDA trace per method and workload, and L4 captures one selected launch per trace. The runner resumes completed captures and retries failed cases up to three times by default.

New results are under results/comparisons/eagle3_b2_k2/, using the same L1_scheduler_step, L2_layerwise, L3_kernel_level, and L4_ncu directories as the canonical hierarchy. The comparison CSV and JSON also reference the existing B8 K8 profiles. Prompts match within an AR/EAGLE-3 pair. The B2 and B8 points use different prompt batches and change both B and K, so the comparison describes two operating points.

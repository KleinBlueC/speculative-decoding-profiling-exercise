# Canonical experiment inputs

- `prompt_traces/`: the exact 30-request ShareGPT and InstructCoder JSONL inputs used by L0 and selected downstream reruns.
- `plans/l0_matrix_plan.json`: the original end-to-end matrix configuration and trace hashes.
- `plans/hierarchical_profile_plan.json`: the L0-to-L4 case selection, instrumentation, analysis configuration, and L1/L3 child-level relationships.
- `plans/batch_scaling_confirmatory_plan.json`: current five-repeat batch-scaling plan with a consistent 0.84 GPU memory utilization. The two-repeat exploratory plan is archived with its results.
- `environment/`: recorded model and container image metadata. Model weights remain outside the repository and are mounted at runtime.

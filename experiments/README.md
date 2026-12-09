# Experiments

`hierarchical_profile/` is the current experiment suite. It owns the canonical inputs, plans, runners, analysis, plots, workflows, and L0–L4 results. `profiling_core/` contains the shared cell runner, instrumentation hooks, workload defaults, and profiling-mode presets.

Within `hierarchical_profile/`, collection scripts live under `runners/`, data processing and audits under `analysis/`, visualizations under `plots/`, and multi-stage launch workflows under `workflows/`. See `hierarchical_profile/docs/EXECUTION_AND_PROFILE_MODES.md` for the mapping from levels to `run_cell.py` modes and external collectors.

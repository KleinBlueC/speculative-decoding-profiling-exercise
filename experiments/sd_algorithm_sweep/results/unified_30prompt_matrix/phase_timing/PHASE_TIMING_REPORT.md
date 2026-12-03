# Four-phase timing for the unified 30-prompt sweep

This is a separate instrumented rerun of the completed end-to-end matrix. It uses the same prompt traces, deterministic prompt sampling seeds, methods, B/k cells, and dataset-specific runtime limits. It does not overwrite benchmark results.

## Coverage

- Expected configurations: 110 (2 datasets × 5 batch sizes × [AR + 5 EAGLE3 k values + 5 Ngram k values]).
- Configurations with phase data: 110/110.
- Expected repeat records: 550; repeat summaries with decode steps: 550/550.
- Raw scheduler-step rows retained: 297612; raw phase invocations retained: 864128.
- AR phase runs are recorded once per dataset and B. The sweep seed rule pairs those prompts with both EAGLE3 and Ngram.
- Pairing/runtime audit: 600/600 checks pass against the original end-to-end run records.

## Measurement definitions

- Drafting: EAGLE3 or GPU Ngram proposal function; zero for AR.
- Target verification: target model forward call(s) in the scheduler iteration.
- Sampling/rejection: token sampling plus speculative rejection-sampling calls.
- System overhead: measured scheduler-iteration wall time minus the three timed categories above.
- The primary summaries include decode-only steps (`new_requests == 0` and `scheduled_tokens > 0`). Prefill and mixed events remain in `phase_step_events.csv` and the original JSON.
- Timing hooks synchronize CUDA around instrumented calls. Treat these as phase attribution, not uninstrumented end-to-end latency; compare end-to-end performance only with the benchmark matrix.

## Files

- `phase_step_events.csv`: all scheduler-step events, including prefill/mixed events.
- `phase_invocations.csv`: each recorded phase-timer invocation.
- `phase_repeat_summary.csv`: decode-step phase means and shares by repeated run.
- `phase_cell_summary.csv`: means and standard deviations across repeats for each dataset/B/method/k cell.
- `prompt_pairing_audit.csv`: confirms prompt IDs, trace hashes and key runtime settings against the original sweep.
- Per-cell `*_step_timings_*.json` and `*_spec_metrics_*.json` files remain the authoritative raw records.

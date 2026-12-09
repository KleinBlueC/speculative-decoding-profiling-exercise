# Matrix audit

## Coverage

- Datasets: ShareGPT and InstructCoder, 30 prompt traces each.
- Concurrency: B=1, 2, 4, 6, 8.
- Draft lengths: k=1, 2, 4, 6, 8.
- Repeats: five per cell.
- Methods: paired AR baselines, EAGLE3, and Ngram.

## Validation

- EAGLE3: 60/60 cells complete; 300/300 raw run files present; 250/250 SD repeats use the same ordered source IDs as their paired AR run.
- Ngram: 60/60 cells complete; 300/300 raw run files present; 250/250 SD repeats use the same ordered source IDs as their paired AR run.
- Every audited run records a 30-prompt pool, 30 eligible prompts, base seed 1729, and exactly B unique selected prompt IDs.
- The low-instrumentation benchmark runs do not collect per-step phase timing. The separate synchronized phase rerun under phase_timing/ covers 110/110 cells with five repeats each; its prompt, trace-hash, and runtime audit passes 600/600 checks. See phase_timing/PHASE_TIMING_REPORT.md.
- Strict output-token equality to AR is not used as a pass/fail criterion because sampled generation can diverge while using the same prompt IDs.

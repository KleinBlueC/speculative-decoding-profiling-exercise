# Unified ShareGPT and InstructCoder Matrix

- Scope: paired AR baselines plus EAGLE3 and Ngram; 30 prompts per dataset; B=1, 2, 4, 6, 8; k=1, 2, 4, 6, 8; five repeats per cell.
- Prompt selection: seeded, without replacement from the fixed 30-prompt trace. The raw files record the base seed, eligible-pool size, and selected source IDs. AR and SD runs are paired by the same ordered source IDs for each dataset, B, and repeat.
- ShareGPT limits: max_model_len=1216, max_tokens=1024, max_num_batched_tokens=128, stop at EOS.
- InstructCoder limits: max_model_len=256, max_tokens=48, max_num_batched_tokens=128, ignore_eos enabled.
- CPU KV offloading is disabled. End-to-end runs use low instrumentation. The selected four-phase, layer, kernel-family, hot-kernel, and NCU analyses are connected in the L1–L6 hierarchy under `experiments/hierarchical_profile/results/`.
- EAGLE3 ShareGPT cells use completed 0.86 runs where available, five recovered cells at 0.86, and three boundary cells at 0.862. EAGLE3 InstructCoder cells use 0.86.
- Ngram ShareGPT cells reuse the completed 30-prompt matrix at 0.86. Ngram InstructCoder cells and their paired AR baselines were run at 0.86 on 2026-12-01.
- Per-cell provenance and GPU memory utilization are recorded in CELL_SOURCES.csv; algorithm outputs are grouped under benchmark/{ar,eagle3,ngram,summary}/.

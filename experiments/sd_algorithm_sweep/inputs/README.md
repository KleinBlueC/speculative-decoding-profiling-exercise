# Unified Matrix Inputs

unified_matrix_plan.json is the source of truth for the end-to-end sweep: dataset traces and hashes, fixed prompt IDs, sample-seed derivation, runtime limits, algorithm settings, and result directory. The separate four-phase run uses the same traces and paired sampling.

- prompt_traces/sharegpt_30.jsonl: fixed 30-prompt ShareGPT pool.
- prompt_traces/instructcoder_30.jsonl: fixed 30-prompt InstructCoder pool.
- container-image.json: published runtime image tag and recorded environment.
- kv_model.json: target and drafter memory metadata.

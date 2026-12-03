# Layer and Kernel Profile Inputs

- matrix_plan.json is the plan for the profile matrix. Its fixed-prefix workload uses the unified sweep trace, whose first InstructCoder row is instructcoder-valid-3849.
- instructcoder_5_unique.jsonl is the exact five-row trace used by the separate historical Nsight AR/EAGLE3 case. Its first row is instructcoder-valid-465, the prompt recorded in both case manifests and raw outputs.
- These inputs serve different profile runs. Do not substitute one trace for the other when reproducing a recorded case.
- Matrix and single-case layer/kernel results are indexed separately under results/.

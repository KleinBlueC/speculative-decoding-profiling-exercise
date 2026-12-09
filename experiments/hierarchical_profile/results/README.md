# Result inventory

- [L0_end_to_end](L0_end_to_end/) contains the reference matrix, run records, and compact phase summaries.
- [Warm3 comparison](repeatability/instructcoder_b8k8_warm3_20261209/B2_B8_comparison/) contains the matched B2K2/B8K8 tables for L0–L4. Its selection manifest is in the parent directory.
- The full phase-event tables, Nsight Systems and Nsight Compute captures, and CUDA Graph run tree are local artifacts. Follow the [reproduction guide](../../../REPRODUCING.md) to collect new profiler results.

The broad matrix selects 15 cases for downstream tracing. The warm3 case study is a separate cohort with matched InstructCoder prompts. The previously generated broad output tree had an L2-to-L3 lineage mismatch with warm3 exports, so new collections should use a fresh output directory and run the cross-level audit before pooling results.

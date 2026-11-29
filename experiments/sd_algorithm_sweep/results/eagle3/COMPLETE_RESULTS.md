# EAGLE3 Sweep: Complete Results

## 1. Research question and conclusion

This study asks when EAGLE3 stops outperforming autoregressive decoding (AR) on an 8 GiB RTX 4060 and why. The result depends on the interaction between concurrency and draft length. Short-to-medium drafts, especially k=2, improve throughput throughout the measured matrix. With long drafts, additional proposal work increasingly exceeds the accepted progress; k=8 approaches parity around B4 and is slower than AR at B6/B8.

This is not a universal rule that higher concurrency makes all SD configurations worse. At B8, EAGLE3 k=1-4 remains faster than AR, and k=2 retains 1.30-1.35x speedup. The more precise conclusion is that high concurrency reduces the margin available to amortize long drafts; low acceptance and increased drafting/verification time then reverse the gain.

## 2. Coverage and validity

- Device/software: RTX 4060 8 GiB, Qwen3-8B-AWQ target, EAGLE3 drafter, vLLM 0.32.0, PyTorch 2.13.0+cu130, greedy decoding.
- Inputs: five fixed prompts from each of InstructCoder and ShareGPT; B=1/2/4/6/8. For B>5, prompts cycle to fill the batch. AR and SD are paired by repeat and source ID.
- Configuration: AR plus EAGLE3 k=1/2/4/6/8; five repeats per dataset/concurrency/method cell; up to 48 generated tokens per request. The matrix contains 60 cells and 300 measured runs.
- Completion: all 60 cells and 300 repeats are present; all 250 SD/AR output comparisons are token-exact.
- Timing: scheduler decode-step wall time is decomposed into Drafting, target Verification, Sampling/rejection, and residual Other. Other includes runtime and uninstrumented gaps. This is phase timing, not Nsight kernel attribution; the macro matrix has no kernel traces.
- Reproduction: `evidence.zip` contains raw run JSON and memory logs. The reproduction script rebuilds the seven matrix CSVs and 35 figures; reconstructed table rows and figure hashes were checked against the archived outputs.

## 3. When does EAGLE3 stop paying off?

Each value is paired throughput speedup: EAGLE3 throughput divided by AR throughput for the same dataset and concurrency. Values above 1 favor EAGLE3.

### InstructCoder

| B | k=1 | k=2 | k=4 | k=6 | k=8 | AR tokens/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.33x | 1.44x | 1.25x | 1.20x | 1.12x | 32.4 |
| 2 | 1.38x | 1.43x | 1.41x | 1.30x | 1.10x | 60.9 |
| 4 | 1.32x | 1.44x | 1.28x | 1.13x | 0.99x | 113.7 |
| 6 | 1.26x | 1.33x | 1.19x | 1.03x | 0.89x | 159.0 |
| 8 | 1.26x | 1.30x | 1.15x | 0.97x | 0.80x | 192.9 |

### ShareGPT

| B | k=1 | k=2 | k=4 | k=6 | k=8 | AR tokens/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.29x | 1.28x | 1.24x | 1.22x | 1.08x | 33.3 |
| 2 | 1.31x | 1.35x | 1.35x | 1.20x | 1.14x | 59.5 |
| 4 | 1.27x | 1.30x | 1.27x | 1.19x | 1.00x | 121.1 |
| 6 | 1.24x | 1.37x | 1.27x | 1.05x | 0.89x | 179.2 |
| 8 | 1.15x | 1.35x | 1.20x | 0.99x | 0.79x | 216.5 |

k=2 is the most robust tested configuration, with 1.28-1.44x speedup across both traces and all B. k=6 is near parity at B8. k=8 is 0.89x at B6 for both datasets and 0.79-0.80x at B8. AR absolute throughput continues to grow with B; SD failure is determined by its ratio against the same-B AR baseline, not by whether SD throughput itself still rises.

## 4. Why: phase timing and acceptance

For InstructCoder at B8, increasing EAGLE3 from k=2 to k=8 raises mean **decode-only** step time from 36.17 ms to 70.34 ms (+94.5%). Drafting increases from 6.10 ms to 23.97 ms (+293%); Verification increases from 22.64 ms to 38.22 ms (+68.8%). Sampling/rejection changes from 0.59 ms to 0.67 ms, and Other from 6.84 ms to 7.48 ms. Meanwhile, the accepted fraction of proposed tokens falls from 43.1% to 13.2%, and EAGLE3/AR throughput speedup falls from 1.30x to 0.80x.

| InstructCoder, B8 | k=2 | k=8 | Change |
|---|---:|---:|---:|
| Mean decode-only step time | 36.17 ms | 70.34 ms | +94.5% |
| Drafting | 6.10 ms | 23.97 ms | +293% |
| Target verification | 22.64 ms | 38.22 ms | +68.8% |
| Sampling/rejection | 0.60 ms | 0.66 ms | +10.6% |
| Other | 6.94 ms | 7.53 ms | +8.5% |
| Accepted proposed-token fraction | 43.1% | 13.2% | -29.8 percentage points |
| EAGLE3 / AR throughput | 1.30x | 0.80x | Gain becomes a loss |

Sampling/rejection does not explain the k=8 regression. The dominant change is substantially more draft work and longer verification, while the accepted fraction drops. Each step pays more without returning enough useful tokens. Phase timing supports this cost/yield explanation, but cannot establish that a GPU kernel is bandwidth-limited.

## 5. Memory: capacity constraints on the 8 GiB card

- AR target loaded weights are about 5.71 GiB, with total consumed memory around 5.84 GiB in the sweep logs.
- With EAGLE3, loaded weights are about 6.45 GiB and consumed memory around 6.59 GiB, an increase of roughly 0.74-0.75 GiB.
- Reported KV-cache budget falls from about 1.00-1.02 GiB for AR to 0.25-0.26 GiB for EAGLE3. Runtime KV capacity drops from roughly 7.3-7.4k tokens to 1.7-1.8k for most EAGLE3 cells.
- Model-derived KV cost is approximately 144 KiB/token for the target and 148 KiB/token for target plus drafter. The small per-token increase alone does not explain the much lower capacity; static drafter weights consume much of the memory budget.

These are vLLM allocator capacity/budget values at model load, not observed per-request allocation or traffic. All selected short-prompt/48-token matrix cells completed. The data indicate a risk for longer contexts and larger active batches, not an OOM cause for the measured k=8 slowdown.

## 6. Synthesis and limits

1. EAGLE3's useful region depends on k and concurrency jointly. k=2 is robust on these two traces; long drafts reach the loss boundary earlier.
2. The k=8 loss is a marginal-yield reversal: drafting and verification cost rise while acceptance falls.
3. The drafter consumes about 0.74 GiB of additional static memory and sharply reduces KV headroom, constraining future concurrency/context scaling. It does not explain the observed slowdown as an OOM event.

Comparison with the MLSys H100 paper should remain qualitative. Both point to the importance of draft cost, acceptance yield, and verification as batch changes. The GPU, batch range, model/quantization, runtime, workload, and timing boundaries differ. In particular, this report's Other is a residual and should not be quantitatively equated with the paper's overhead bucket. The current data do not establish a hardware-specific kernel penalty relative to H100.

Scope: five fixed prompts per dataset, five repeats per cell, 48-token output cap, one target/drafter pair, and greedy decoding. These results characterize this matrix, not all vLLM traffic. See [detailed trends and figures](REPORT.md), the [unified AR/EAGLE3/Ngram synthesis](../summary/COMPLETE_RESULTS.md), and the per-cell CSVs in this directory.

## 7. Reproduction

To rebuild the archived EAGLE3 tables and figures without a GPU, run from the repository root:

```bash
python3 -m pip install -r experiments/sd_algorithm_sweep/requirements-analysis.txt
bash experiments/sd_algorithm_sweep/scripts/reproduce-archived-results.sh
```

The command expands the archived raw run records and writes reconstructed runs, CSVs, and PNGs under `experiments/sd_algorithm_sweep/reproduced-results/`. It verifies 60 cells, 300 repeats, 250/250 token-exact checks, table content, and PNG hashes.

# RTX 4060 EAGLE3 实验：完整结果叙述

## 1. 研究问题与结论

本实验回答：在 RTX 4060 8 GiB 上，EAGLE3 何时不再比 autoregressive decoding（AR）快，原因是什么？结果显示，决定收益的不是并发度或 draft length 单独一个变量，而是两者的交互：**短到中等 draft（尤其 k=2）在整个已测并发矩阵中稳定获益；长 draft 的新增候选工作逐渐超过其接受收益，k=8 从 B4 附近开始持平或落后，B6/B8 明确慢于 AR。**

这不是“并发越高，SD 越差”的普遍规律。B8 时 k=1–4 仍然比 AR 快，k=2 仍有 1.30–1.35× speedup。更准确的结论是：**高并发压缩长 draft 的收益空间；draft 过长时，低接受率与更高的 draft/verification 时间共同造成性能反转。**

## 2. 实验覆盖与数据可信度

- 设备/软件：RTX 4060 8 GiB、Qwen3-8B-AWQ target、EAGLE3 drafter、vLLM 0.32.0、PyTorch 2.13.0+cu130、greedy decoding。
- 输入：InstructCoder 和 ShareGPT 各 5 条固定 prompt；B=1/2/4/6/8。B 超过 5 时循环使用这 5 条 prompt 填满 batch；AR 与 SD 按 repeat 和 source ID 配对。
- 配置：AR 加 EAGLE3 k=1/2/4/6/8；每个数据集、并发度、方法配置重复 5 次，共 60 个 cell、300 次运行。每条生成最多 48 个 token。
- 完成性：60/60 cells 完成，300/300 repeats 存在；250 个 SD/AR 对照均 token-exact（100%）。
- 计时：按 scheduler decode step 采集 step wall time，并拆为 Drafting、target Verification、Sampling/rejection、Other。Other 是 step wall time 扣除前三段的残差，包含运行时和未单独计时的间隙。它不是 Nsight kernel 归因；本矩阵没有 Nsight kernel trace。
- 复现：`evidence.zip` 保存全部原始运行 JSON 和 memory log；仓库脚本已从该归档重建 7 份分析 CSV 和 35 张图。重建 CSV 内容逐行匹配已提交结果（忽略 CRLF/LF 差异），PNG SHA-256 完全一致。

## 3. When：收益在哪些配置消失？

下表是每个 cell 的 paired throughput speedup（EAGLE3 throughput / 同数据集、同 B 的 AR throughput）。数值大于 1 表示 SD 更快。

### InstructCoder

| B | k=1 | k=2 | k=4 | k=6 | k=8 | AR tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.33× | 1.44× | 1.25× | 1.20× | 1.12× | 32.4 |
| 2 | 1.38× | 1.43× | 1.41× | 1.30× | 1.10× | 60.9 |
| 4 | 1.32× | 1.44× | 1.28× | 1.13× | 0.99× | 113.7 |
| 6 | 1.26× | 1.33× | 1.19× | 1.03× | 0.89× | 159.0 |
| 8 | 1.26× | 1.30× | 1.15× | 0.97× | 0.80× | 192.9 |

### ShareGPT

| B | k=1 | k=2 | k=4 | k=6 | k=8 | AR tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.29× | 1.28× | 1.24× | 1.22× | 1.08× | 33.3 |
| 2 | 1.31× | 1.35× | 1.35× | 1.20× | 1.14× | 59.5 |
| 4 | 1.27× | 1.30× | 1.27× | 1.19× | 1.00× | 121.1 |
| 6 | 1.24× | 1.37× | 1.27× | 1.05× | 0.89× | 179.2 |
| 8 | 1.15× | 1.35× | 1.20× | 0.99× | 0.79× | 216.5 |

**读法：**k=2 是最稳健的点，在两种 trace、所有 B 上均有 1.28–1.44× speedup。k=6 到 B8 接近或略低于持平。k=8 在 B6 两组都降到 0.89×，B8 分别为 0.80× 和 0.79×。AR 的绝对 throughput 随 B 增长；SD 是否“失败”要看相对同 B AR 的 speedup，而不是 SD 的绝对 tok/s 是否还在增长。

![E2E speedup versus AR across concurrency](figures/e2e_speedup_vs_ar.png)

## 4. Why：阶段计时和接受率说明了什么？

在 B8、InstructCoder 上，k=2 到 k=8 的每 decode step 平均从 47.16 ms 增至 79.50 ms（+68.6%）。其中 Drafting 从 6.31 ms 增至 23.81 ms，Verification 从 33.31 ms 增至 47.51 ms；Sampling 仅从 0.60 增至 0.66 ms，Other 从 6.94 增至 7.53 ms。与此同时，proposed token 的接受比例由 43.1% 降至 13.2%，即约 69% 的相对下降。对应 EAGLE3/AR throughput speedup 从 1.30× 掉到 0.80×。

| InstructCoder, B8 | k=2 | k=8 | 变化 |
|---|---:|---:|---:|
| 平均 decode-step 时间 | 47.16 ms | 79.50 ms | +68.6% |
| Drafting | 6.31 ms | 23.81 ms | +277% |
| Target verification | 33.31 ms | 47.51 ms | +42.6% |
| Sampling/rejection | 0.60 ms | 0.66 ms | +10.6% |
| Other | 6.94 ms | 7.53 ms | +8.5% |
| 提议 token 接受比例 | 43.1% | 13.2% | −29.8 个百分点 |
| EAGLE3 / AR throughput | 1.30× | 0.80× | 由获益转为落后 |

因此 k=8 的损失不是 sampling/rejection 开销导致的。主要变化是更长草稿显著增加 drafting 工作，同时 verification 也更久；但被接受的提议 token 占比大幅降低。**每轮付出更多 draft 与验证成本，却更难换回足够的有效 token。**这解释了为何 k=8 在高并发时反转。阶段数据支持这个成本收益机制，但不能单凭阶段计时断言具体 GPU kernel 已受显存带宽限制。

![每步四阶段绝对时间](figures/stage_time_concurrency_instructcoder.png)

![随并发变化的阶段占比](figures/time_share_concurrency_instructcoder_b8.png)

## 5. Memory：4060 上的容量约束

- AR target 权重加载约 5.71 GiB，日志报告总 consumed memory 约 5.84 GiB。
- 加载 EAGLE3 后权重约 6.45 GiB，consumed memory 约 6.59 GiB；相对 AR 增加约 0.74–0.75 GiB。
- vLLM 报告的可用 KV cache budget 从 AR 约 1.00–1.02 GiB 降至 EAGLE3 约 0.25–0.26 GiB；KV token capacity 从 AR 约 7.3–7.4k tokens 降至 EAGLE3 约 1.7–1.8k tokens。
- 模型结构推算的 KV 成本约为 target 144 KiB/token、target+drafter 148 KiB/token。这个每 token 理论增量（约 4 KiB）很小；容量下降主要与 drafter 权重占去的静态显存预算相符。

这些 capacity 是加载配置时 vLLM 的 KV allocator 容量/预算，不等于每条请求实际分配或访问的 KV bytes。内存结果说明 8 GiB 卡上的 EAGLE3 静态权重显著挤占了 KV headroom，但本矩阵所有选定配置都能以短 prompt/48-token cap 完成；不能据此推断更长上下文下也不会 OOM。

![两种算法的静态权重占用](figures/static_memory_by_method.png)

![InstructCoder 的运行时 KV capacity](figures/runtime_kv_memory_instructcoder.png)

## 6. 综合 insight、适用边界

这组 RTX 4060 数据支持三点：

1. **EAGLE3 的高收益区由 k 控制，且与 B 交互。**k=2 对当前两个 prompt 集合最稳健；长 draft 的收益边界明显更早到来。
2. **k=8 的失败表现为边际收益反转。**B 从 1 增至 8 时，k=8 的相对收益从约 1.08–1.12× 降到约 0.79–0.80×；高 k 的更长 drafting 和 verification step 配上低接受率使 speculative work 难以摊销。
3. **8 GiB 显存使 EAGLE3 有明显静态容量代价。**约 0.74 GiB 的 drafter 权重增量对应 KV headroom 明显收窄。这是并发/上下文扩展的资源上限风险；它与已经测到的 throughput 反转是相关的运行约束，但不能把本次 k=8 变慢直接归因于 KV cache OOM，因为矩阵均完成且没有报告 OOM。

与 MLSys 论文的比较应限于定性趋势：长 draft 成本、接受收益和阶段迁移的重要性方向一致。两者 GPU、batch 范围、模型/量化、运行时、输入输出和计时边界不一样；本地 Other 是残差，不能与论文的 overhead bucket 直接对齐。因此这份数据不能单独支持“4060 相对 H100 的某个 kernel 更慢”这类硬件因果结论。

**实验边界：**每个数据集只有 5 个固定 prompt，每个配置 5 次重复，输出最多 48 tokens，只有单一 target/drafter 和 greedy decoding。结果适合作为该工作负载与 4060 配置的矩阵结论，不应外推成所有 vLLM 服务流量的通用阈值。更细节的 35 张图及论文比较见[完整趋势报告](REPORT.md)；所有逐 cell、逐 repeat、逐 step 数据分别在 [cell_summary.csv](cell_summary.csv)、[run_summary.csv](run_summary.csv)、[per_step_timing.csv](per_step_timing.csv) 和 [acceptance_by_position.csv](acceptance_by_position.csv)。

## 7. 完整复现入口

无 GPU 重建归档实验中的分析表与图：

```bash
python3 -m pip install -r requirements-analysis.txt
scripts/reproduce-archived-results.sh
```

命令会展开 `evidence.zip` 中的 1020 份运行记录/日志片段，重新分析，并在 `reproduced-results/` 留下完整展开数据、CSV 和 PNG。检查结果为 60/60 cells、300/300 repeats、250/250 token-exact 对照；CSV 行与已提交结果一致，35 张 PNG 字节一致。


GPU 全矩阵重跑入口是 `scripts/run-matrix.sh`（通过 Docker ENTRYPOINT 即 `docker run ... IMAGE`）。需要用户提供/下载 `inputs/provenance.json` 中精确 revision 的 Qwen3-8B-AWQ 和 EAGLE3 权重并挂载到 `/models`，然后将 traces 挂载到 `/data`、结果目录挂载到 `/results`。大权重未复制进仓库。本次审计时 Windows Docker Desktop 的 Linux Engine API 返回 HTTP 500，且 `kleinbluec/profile-vllm-sd:latest` 对匿名拉取返回 401；因此本次完成的是**归档原始实验数据的完整无 GPU 复现验证**，没有在本次会话里重新启动 GPU 容器。精简镜像文件及 ID、SHA-256 记录在 [container-image.json](../inputs/container-image.json)。

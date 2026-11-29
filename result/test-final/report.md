# 冻结方案的最终 Test 实验报告

实验日期：2026-11-29（America/Los_Angeles）。

## 1. 本轮回答的问题与结论范围

本轮检验在 October Validation 上选定的 Student 方案，能否在时间更晚的 November–December Test 上保持质量与成本收益。模型、训练数据量、提示词、门控阈值和价格假设均在 Student Test 推理前冻结；未重训、未新增 Teacher API 调用、未扫描 Test 阈值。既有 Teacher Test 输出此前已收集和汇总，因此本轮是 Student 的预先冻结最终评价，不宣称 Teacher Test 完全盲测。

Test 共 **2,024 条**。Teacher 准确率 **79.45%**，Macro-F1 **0.6595**。
预选质量方案 Gemma n1000 + 0.96 门控达到 **79.25%** / **0.6561**，预测未来 5,000 条的计算费用节省 **-1.84%**。
预选成本方案 LR n9000 + 0.60 门控达到 **78.21%** / **0.6393**，计算费用节省 **85.67%**；平衡方案 0.68 门控为 **78.75%** / **0.6455**，节省 **79.19%**。

“质量”“成本”“平衡”是 Validation 阶段确定的方案名称，不代表重新根据 Test 排名选出全局最优。

## 2. 数据隔离、冻结选择与复现

History：2024 年 1–9 月，9,159 条（Teacher 有效标签 9,155 条）；Validation：10 月，1,013 条；Test：11–12 月，2,024 条。原始 ID、全文 SHA-256、Teacher 裁剪后文本 SHA-256、参考标签与时间顺序逐条核对；跨分区重复 ID/文本检查通过。

| 角色 | 固定模型 | 固定门控 | Validation 选择依据 |
|---|---|---:|---|
| 主质量方案 | Gemma3-270M-IT LoRA n1000 | 0.96 | Macro-F1 ≥ 0.6633 下最高 Accuracy，同分取低成本 |
| 主成本方案 | BGE-small-en-v1.5 + LR n9000 | 0.60 | 相同 Validation F1 下限下最低成本 |
| 次要平衡方案 | 同一 LR n9000 | 0.68 | 用户批准的质量/成本平衡方案 |

同时报告两份底层纯 Student 和 Always Teacher。0.6633 仅为先前 Validation 选择条件；不作为 Test 再筛选规则。两种方法样本量不同，因此比较的是预选部署方案，不是等数据量下模型架构优劣。

协议 SHA-256：`2c005303bf046bf20c18faf589d6b9cf0fc87a3792cfe6f2c2210153cbd54087`。完整模型 revision、adapter/head 哈希、49 项源文件哈希及有序 Test ID 见 [protocol.json](protocol.json)。

## 3. 实际运行了什么

在原 Quadro RTX 6000 上，两份固定模型分别完成 3 遍 × 2,024 条推理，共 **12,144 条模型输出**。每遍用相同的前 20 条 Teacher 标签有效 History 请求预热。第 0 遍固定用于质量统计，第 1/2 遍仅核查数值一致性与计时；没有选择最好的一遍。

Gemma 使用 FP32、batch=1、v3 提示词、贪心严格生成，最多 2 次尝试；置信度另做一次首 token 前向，保留 A–E 五路概率及其在词表中的概率质量。BGE 使用 FP16、在线 batch=1、全文分块、384 维向量和已保存的 LR 参数，不调用 fit。门控严格使用 confidence < threshold；相等时保留 Student；非法输出不强行修复，按错误计。

Teacher fallback 使用历史 Teacher 逐条输出离线回放。真实混合服务的网络排队、Teacher API 延迟没有测量。本轮最初一次启动因默认缓存路径不含 BGE 而在加载阶段停止；指定现有离线缓存后恢复，未下载或替换模型，未改变冻结协议。失败日志保留在 inference.log。

## 4. Test 总体质量与 Teacher 比较

| 方案 | 正确/2024 | Accuracy | Macro-F1 | Teacher 一致率 | 回退率 | 非法输出 |
|---|---:|---:|---:|---:|---:|---:|
| Teacher | 1608 | 79.45% | 0.6595 | 99.90% | 100.00% | 2 |
| Gemma n1000 / pure | 1369 | 67.64% | 0.4912 | 76.63% | 0.00% | 47 |
| LR n9000 / pure | 1541 | 76.14% | 0.6024 | 86.22% | 0.00% | 0 |
| Gemma / gate .96 | 1604 | 79.25% | 0.6561 | 99.41% | 76.33% | 2 |
| LR / gate .60 | 1583 | 78.21% | 0.6393 | 91.95% | 11.91% | 1 |
| LR / gate .68 | 1594 | 78.75% | 0.6455 | 94.07% | 17.69% | 1 |

Teacher 自身一致率按有效标签计，非法标签不算一致，因而可能低于 100%。一致率高说明模仿 Teacher 更接近，并不自动等于参考标签准确率更高。

| 固定门控方案 | ΔAccuracy vs Teacher（百分点） | 配对 Bootstrap 95% CI | ΔMacro-F1 | ΔF1 的 95% CI（×100） |
|---|---:|---|---:|---|
| Gemma / gate .96 | -0.198 | [-0.445, +0.049] | -0.0034 | [-0.756, -0.040] |
| LR / gate .60 | -1.235 | [-2.421, -0.099] | -0.0202 | [-4.038, +0.056] |
| LR / gate .68 | -0.692 | [-1.680, +0.296] | -0.0140 | [-3.227, +0.334] |

配对 Bootstrap 按同一组 Test ID 重采样 2,000 次，seed=42，使用百分位 95% 区间。这些区间量化逐条请求的重采样不确定性。相等或非劣效需要事先设定容许差距及相应检验。

纯 LR 比纯 Gemma 多判对 **172 条**。门控后，Gemma 与 Teacher 的准确率差为 **-0.20 个百分点**，代价是 **76.33%** 的请求仍由 Teacher 给出最终标签。

## 5. Validation → Test 与类别分析

![Validation 与 Test](figures/01_validation_vs_test.png)

BGE 的 Validation 对照使用此前 batch=1 回放第 0 遍，避免将 batch=64 数值差异混入跨分区比较。Gemma 使用同一严格生成和独立置信度口径。Validation 已参与选择，Test 是时间更晚的新分布，两者之差不能单独归因于过拟合或门控失效。

| 方案 | Val Accuracy → Test | Val Macro-F1 → Test | Val Agreement → Test |
|---|---|---|---|
| Teacher | 78.58% → 79.45% | 0.6833 → 0.6595 | 99.90% → 99.90% |
| Gemma n1000 / pure | 67.82% → 67.64% | 0.5430 → 0.4912 | 76.41% → 76.63% |
| LR n9000 / pure | 75.02% → 76.14% | 0.6227 → 0.6024 | 83.61% → 86.22% |
| Gemma / gate .96 | 78.87% → 79.25% | 0.6854 → 0.6561 | 99.21% → 99.41% |
| LR / gate .60 | 77.49% → 78.21% | 0.6638 → 0.6393 | 90.42% → 91.95% |
| LR / gate .68 | 78.58% → 78.75% | 0.6856 → 0.6455 | 92.79% → 94.07% |

Test 类别计数为 A=207、B=149、C=1,204、D=389、E=75。六个方案从 Validation 到 Test 都出现 Macro-F1 下降。以 LR 0.68 为例，C 类召回率为 90.70%，B 类为 23.49%。总体准确率受占比近六成的 C 类影响，Macro-F1 给五类相同权重。

![类别质量与回退纠错](figures/02_class_quality_and_fallback_errors.png)

| 方案 | 回退修复 Student 错误 | 回退引入新错误 | 回退但标签不变 | 比 Teacher 多判对 | 比 Teacher 少判对 |
|---|---:|---:|---:|---:|---:|
| Gemma / gate .96 | 304 | 69 | 1082 | 1 | 5 |
| LR / gate .60 | 66 | 24 | 124 | 60 | 85 |
| LR / gate .68 | 92 | 39 | 198 | 45 | 59 |

前两列比较同一个 Student 在门控前后，后两列比较最终混合输出与 Teacher。把 LR 门控从 0.60 提高到 0.68 后，额外回退 **117 条**，修复其中 26 条，覆盖 15 条原本正确的输出，净增 **11 条正确分类**。完整每类 Precision/Recall/F1 与含非法输出列的混淆矩阵分别见 class_metrics.csv 和 confusion_matrices.csv。

## 6. 成本：实际 Test 工作量与未来 5,000 条预测

沿用第二阶段同一价格场景：GPU $0.50/小时、利用率 100%；Teacher 输入 $0.15/百万 token、输出 $0.60/百万 token，缓存命中率 0，价格快照 2026-11-27。这是固定假设下的可比成本模型，本轮没有重新查询市场报价。GPU 使用 CUDA 同步墙钟时间，包括请求预处理与 LR head 所需的主机时间，按占用 GPU 主机的同一费率折算。

`总成本 = 冻结固定成本 F + H × mean(Student GPU 时间 × 0.5/3600 + fallback × 逐条 Teacher token 成本)`。Gemma 门控包含独立置信度前向，纯生成方案不包含；BGE 五路概率随 LR 推理产生。Teacher 成本包括原有重试 token，用每条真实 token 长度计价，不把回退比例直接乘以全局均价。

F 沿用第二阶段训练、预处理、模型载入、保存、部署与 Validation 支出；本轮 Test 评价、重复测量、制图不再次摊入一次部署。已由流式业务产生的 History Teacher 标签视为共同沉没成本；如果专门购买训练标签，需要另加标注费用。

| 方案 | 固定 F ($) | Test 2024 条总成本 ($) | 未来 5000 条总成本 ($) | 节省比例 | 单请求边际节省 ($) | 回本请求数 |
|---|---:|---:|---:|---:|---:|---:|
| Teacher | 0.000000 | 0.317865 | 0.785240 | 0.00% | 0.00000000 | — |
| Gemma n1000 / pure | 0.076682 | 0.101066 | 0.136920 | 82.56% | 0.00014500 | 529 |
| LR n9000 / pure | 0.003032 | 0.006520 | 0.011650 | 98.52% | 0.00015532 | 20 |
| Gemma / gate .96 | 0.084101 | 0.373784 | 0.799721 | -1.84% | 0.00001392 | 6041 |
| LR / gate .60 | 0.003032 | 0.047344 | 0.112499 | 85.67% | 0.00013515 | 23 |
| LR / gate .68 | 0.003032 | 0.067963 | 0.163435 | 79.19% | 0.00012497 | 25 |

2024 条列按实际 Test token 和测得时间折算，仍是模型化费用而非新增 API 账单；5000 条列按 Test 请求分布外推，并不代表实际运行了 5000 条独立新请求。所有方案从各自 Student 就绪后计相同的未来请求数，训练等待期不混入该横轴。

![成本、准确率与费用组成](figures/03_cost_accuracy_and_components.png)

GPU 单机空闲常驻、服务编排、网络与运维等未计入；利用率下降或 Teacher 缓存折扣会改变收益。所有价格敏感性结论应沿用第二阶段边界，不能仅凭这一价格点推断实际业务利润。

## 7. 分类错误损失与净收益

`净收益 = Teacher计算费 − 方案计算费 − λ × H × (方案错误率 − Teacher错误率)`。比较的是相对 Teacher 多出来的分类错误成本，Teacher 本身的错误同样会造成损失。λ 取每次错误 $0、$0.001、$0.01、$0.1、$1；对所有类别暂用同一损失。

| 预选方案 | λ=0 | λ=.001 | λ=.01 | λ=.1 | λ=1 |
|---|---:|---:|---:|---:|---:|
| Gemma / gate .96 | -0.0145 | -0.0244 | -0.1133 | -1.0026 | -9.8959 |
| LR / gate .60 | +0.6727 | +0.6110 | +0.0552 | -5.5031 | -61.0862 |
| LR / gate .68 | +0.6218 | +0.5872 | +0.2760 | -2.8367 | -33.9632 |

![回本与错误损失净收益](figures/04_payback_and_error_loss.png)

以本次 Test 的点估计，5,000 条请求采用 LR 0.68 比 0.60 多花 $0.0509，预计少错 27.2 条。两档 LR 净收益在每次错误约 **$0.0019** 时相交。在预设的 $0.01 档，0.68 的点估计收益更高。该交点取决于本批请求的错误差。配对 Bootstrap 区间和 Teacher 基准一并导出，供结合业务错误损失判断。

## 8. 延迟、重复性与审计

下表为各模型 3 遍的平均请求均值；完整逐遍 p50/p95 见 timing.csv。它们是本地 Student 服务阶段耗时，不是含 Teacher API 的线上混合端到端延迟。

| 模型/模式 | 三遍平均单请求时间 (ms) |
|---|---:|
| gemma / pure | 86.743 |
| gemma / gated | 140.071 |
| bge / pure | 12.410 |
| bge / gated | 12.410 |

重复推理相对于 rep0 共 0 处标签差异、0 处门控去向差异；具体置信度最大差异见 repetition_parity.csv。
实测研究阶段（六遍推理+载入+预热）合计 942.83 秒；仅是所计时阶段的总和，不代表包含审计、磁盘等待等的完整租机账单，也未计入部署 F。

SQLite 完整性、49 项源文件哈希、模型哈希、2024 个 ID 的六遍完整覆盖、概率、严格输出重试、逐条路由与时间组成均通过核对。Accuracy 和 Macro-F1 另由 sklearn 独立复算一致。所有质量指标使用完整 Test 分母，包括非法输出。逐条费用加总与总成本公式一致，回本点前后的整数请求数也已核对。

## 9. 文件与复现入口

- [冻结协议](protocol.json)及 [SHA-256](protocol.sha256)：选择依据、运行配置、完整输入身份。
- [原始 SQLite](run.sqlite)、[完整 JSONL](predictions.jsonl.gz)、[扁平预测 CSV](predictions.csv.gz)、[门控逐条结果](routing.csv.gz)。
- [总体质量](metrics.csv)、[类别质量](class_metrics.csv)、[混淆矩阵](confusion_matrices.csv)、[Validation 对照](validation_comparison.csv)。
- [费用](costs.csv)、[收益](net_benefit.csv)、[回本曲线数据](payback_curves.csv)、[Bootstrap 区间](bootstrap_intervals.csv)。
- [计时](timing.csv)、[载入/预热会话](sessions.csv)、[重复一致性](repetition_parity.csv)、[审计](audit.json)、[所有产物哈希](artifact_sha256.json)。
- figures/ 提供四组 PNG 与 PDF；历史综合报告与 PPT 保持原样。

```bash
# 协议已存在时禁止再次 prepare；推理可从 SQLite 续跑。
HF_HUB_OFFLINE=1 HF_HUB_CACHE=/home/ubuntu/LLM-JIT/.cache/huggingface/hub \
  .venv/bin/python code/evaluate_frozen_test.py infer
MPLCONFIGDIR=/tmp/llm-jit-matplotlib .venv/bin/python code/evaluate_frozen_test.py analyze
.venv/bin/python -m unittest discover -s code -p 'test_*.py'
```

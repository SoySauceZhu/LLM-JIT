# LLM-JIT 演示讲解稿

正文 15 页。英文逐字稿以约 9 分 30 秒为目标。第 16–20 页用于答辩补充。

最终 Test 中，BGE+LR n9000 的 0.68 门控准确率为 78.75%，Teacher 为 79.45%。以 Test 请求分布外推 5,000 条时，预计计算费用节省 79.19%，Student 就绪后约 25 条回本。0.60 门控预计节省 85.67%，23 条回本。

## 逐页解释

### 01 Just-in-time distillation for text classification

本报告回答一个部署问题：随着 Teacher 标签积累，何时训练 Student、如何回退，才能兼顾质量和收益。核心结果是 BGE + LR 在当前价格假设下具有明显经济优势，两档 LR 门控在最终 Test 的成本外推中仍有明显优势。

### 02 Earlier requests train a Student for future traffic

我们用 2024 年的房贷投诉模拟同一热点持续到达。1 至 9 月有 9,159 条历史请求，其中 9,155 条 Teacher 标签有效。每个 n 从相同基座独立训练，再在相同的 1,013 条 10 月验证样本上评价。成本比较从各模型就绪后开始，各服务未来 5,000 条，不是所有模型共享一个含等待期的 5,000 条流。11 至 12 月的 2,024 条 Test 用于最终评价，使用事先固定的 Student 和门控阈值。

### 03 Two deployment candidates, one quality comparator

主要经济比较是 Gemma3 270M LoRA 与 BGE small 加 LR。Gemma3 使用 rank 8、三轮训练、学习率 2e-4，有 368,640 个可训练参数。BGE 冻结，产生 384 维文本向量，LR 只有 1,925 个参数。Qwen3 0.6B 作为第一阶段质量对照，但尚未具备同口径完整门控与成本测量，因此不进入主经济排名。共归档 36 组 LoRA 训练和 12 个 LR 拟合头，39 个标准评估节点包括各家 n0。

### 04 More labels improve accuracy, with local reversals

横轴为训练标签数，纵轴为 CFPB 参考准确率。所有模型用同一组验证请求，所以可以逐条比较。Qwen3 n8000 最高 77.10%，Teacher 为 78.58%。BGE n7000 达到 75.12%，Gemma3 n8000 为 74.83%。曲线存在回落，不能说每增加数据所有指标就都上升。n0 的生成模型提示中含固定示例，因此不能简单称为 zero-shot。

### 05 Pure Students remain below the Macro-F1 target

Macro-F1 对五类等权，能揭示多数类准确率掩盖的问题。质量门槛设为 Teacher 的 Macro-F1 减 0.02，即 0.6633。现有纯模型配置都未达标。右图是一致率，回答的是是否复制 Teacher，而不是是否匹配 CFPB 标签。Teacher 自身与参考标签有分歧，因此一致率增加不一定带来准确率增加。

### 06 GPU hourly rate and Teacher token pricing

实验在 NVIDIA Quadro RTX 6000（Turing、24 GB）上测量用时。我们按同型号单卡整机报价给用时定价。centron 的 GPU 为 €0.2764/h，加 8 vCPU（8 × €0.0023）、32 GB RAM（32 × €0.0026）和 640 GB SSD（640 × €0.00007），合计 €0.4228/h。按 ECB 2026-11-27 的汇率 1.0957 美元/欧元，折算为税前 $0.4633/h，向上取整到 $0.50/h 作为主场景。Akamai 同型号和配置的 $1.50/h 用于高价情景。GPU 报价核对于 2026-11-29。用实测占用秒数乘小时价并除以 3,600 得到 GPU 成本。这是实例占用时间分摊，centron 按已启动的整小时计费，实际预算要再核对计费规则和空闲时间。Teacher 按归档 token 用量（含重试）计费，输入不计缓存。

### 07 Frozen embeddings need much less upfront investment

图中是无门控策略的一次性完整投入，不仅是优化器训练时间。Gemma3 n9000 固定费用约 0.57893 美元，BGE 加 LR 约 0.00303 美元。右侧把 BGE 纵轴放大，所以不能直接比较两图线的斜率。Gemma3 n9000 优化本身约 4,043 秒；BGE 9,000 条特征编码约 14.79 秒，LR 拟合约 2.69 秒。门控 Gemma3 还要追加一次验证置信度的固定费用。

### 08 Fallback improves quality while consuming savings

规则是置信度低于阈值才回退，阈值相等时保留 Student。左图展示两种 n9000 策略的最终错误率，Teacher 也会出错，所以错误曲线可以局部上升。右图展示总成本，提高阈值带来更多付费 Teacher 调用。BGE 阈值 0.68 时回退 18.56%，准确率为 78.58%，Macro-F1 为 0.6856。Gemma3 主规则保留原始无效生成，未偷偷加入强制失败回退。

### 09 Payback depends on training size and fallback

每条曲线从 Student 就绪后开始，起点是固定费用的负值。阈值选取每个节点中满足 F1 门槛的最低费用策略。Gemma3 n2000 约 1,682 条回本，n9000 约 5,948 条，超过本场景 5,000 条热点。BGE 这些节点回本仅需 11 至 23 条。所有节点获得同样 5,000 条未来服务机会；等待数据积累的机会成本没有混进该比较。

### 10 BGE .68 matches Teacher accuracy on Validation

这是核心比较图。横轴是包含固定投入的总费用，纵轴是参考准确率。空心点为无门控，实心点为门控。BGE n9000 阈值 0.60 是满足 F1 门槛的最低费用策略，节省 85.58%，但准确率比 Teacher 低约 1.09 个百分点。提高到 0.68 后，观察准确率与 Teacher 同为 78.58%，仍节省 79.65%。灰线是全部候选中的准确率成本 Pareto 前沿，不表示连续中间点都是实测策略。

### 11 Validation suggests a trade-off in error costs

净收益等于 Teacher 计算费用减策略费用，再减去新增错误数量乘每次错误损失。Teacher 的错误也计入基线。左图放大低损失区间，BGE 0.60、0.64、0.68 之间发生切换。右图显示高损失时 Gemma3 n1000 阈值 0.96 的点估计会胜出，但只依据验证集比 Teacher 多答对 3 条。最终 Test 上，Gemma 门控比 Teacher 少判对 4 条，见第 13–15 页。配对准确率差区间跨过零，不能把高损失放大的收益当成已证实的生产收益。

### 12 Frozen policies on the November–December Test

10 月 Validation 选定两个 Student 和三档门控后，固定 Gemma3 n1000、阈值 0.96，以及 BGE+LR n9000、阈值 0.60 与 0.68。11–12 月的 2,024 条 Test 按时间留出。两份模型各推理三遍，第 0 遍用于质量，三遍用于计时。Teacher 使用已归档输出。纯 BGE+LR 与纯 Gemma3 的准确率分别为 76.14% 和 67.64%。跨月份看，Teacher 和三个门控方案的准确率点估计均上升，Macro-F1 均下降。

### 13 BGE + LR .68 saves 79% at 5,000 requests

最终 Test 中，Teacher 准确率 79.45%。BGE+LR 门控 0.68 为 78.75%，差 -0.69 个百分点，配对 Bootstrap 95% 区间为 -1.68 to +0.30 pp。Gemma 门控最接近 Teacher，但 76.33% 请求由 Teacher 完成，在 5,000 条时预计费用比 Teacher 高 1.84%。两档 BGE+LR 均有显著的账面成本下降。图中纵轴使用实测 Test 准确率，横轴把 Test 的计时、Token 和路由外推到 5,000 条。

### 14 BGE + LR pays back after 23–25 requests

回本请求数从 Student 就绪后开始，按固定费用除以每条边际节省并向上取整。BGE+LR 两档分别需要 23 和 25 条，Gemma3 需要 6,041 条。示例中，同一热点方案每秒实际完成 50 条适用请求，对应 BGE+LR 约 0.46–0.50 秒。这个换算从就绪后起算，实际吞吐还受到批处理、硬件容量和 Teacher 回退影响。积累训练样本与训练上线耗时应加在前面。右图将分类错误损失计入净收益。沿用计时与回退，仅将 GPU 价格改为 $1.50/h 时，BGE+LR 0.68 在 5,000 条下仍估计节省 76.22%，75 条回本。主图按占用时间分摊，实际账单还应考虑云厂商的整小时计费和空闲时间。

### 15 Test results for deployment decisions

用相同口径比较 Teacher 和三项冻结策略。Gemma3 的准确率差最小，但在这一请求量下没有计算费用优势。错误损失取每次 0.01 美元时，BGE+LR 0.68 相对 Teacher 的净收益点估计为 0.276 美元，高于 0.60 的 0.055 美元。两档 LR 的点估计在每次错误约 0.0019 美元时相交。上线前测量的是实际热点吞吐、Teacher 回退延迟、GPU 占用率和错误损失；这些量决定计算费用优势是否转化为业务收益。

### 16 Minority classes explain part of the quality gap

B 类和 E 类样本少，各模型这些类别的召回率明显偏低。C 类占验证集 55.48%，仅预测 C 就有看似不错的准确率，但 Macro-F1 很低。表中每个 Student 选择标准曲线的最高准确率节点，不能混称是所有类别都最好的节点。

### 17 High confidence does not guarantee correctness

这里用 Gemma3 n9000 首 Token 五选一结果做诊断，与主经济分析的严格生成口径区分。最高置信组平均置信度 98.80%，实际参考准确率 87.80%。还存在 29 条严格生成空回复，其五类内概率却在 80.55% 至 91.38%，因为五个标签在完整词表里的概率总和很低。这个结果解释了为什么置信度筛选有用，但不能直接当正确概率，也不能自动处理输出失败。

### 18 Training triggers occur at different stream positions

这页对应最初的手绘图。训练前所有请求由 Teacher 处理，所以相对 Teacher 净节省是零。达到前缀时扣除固定投入，然后按单位节省开始累积。横轴以有效训练标签数 n 标出触发节点，再追加各自未来请求数，不是实际历史请求编号，每条线都再向右延伸 5,000。不同线的终点不是同一个全局请求时刻，训练期间新增到达量未建模。

### 19 Idle capacity and cached API inputs reduce savings

同一模型的经济结果依赖资源付费方式。如果 GPU 长时间闲置却持续计费，应把活跃服务时间按占用率放大。另一方面 Teacher 缓存命中降低输入 API 单价，也会压缩 Student 价值。图中固定 BGE n9000、阈值 0.68，每条曲线改变缓存比例，横轴改变服务占用率。这里的缓存比例是假设，因为历史用量没有提供真实缓存命中字段。

### 20 What Teacher fallback changes on Test

LR 阈值从 0.60 提到 0.68 后，多回退 117 条。其中 26 条修复 Student 错误，15 条覆盖 Student 原来的正确答案，净增 11 条正确分类。五类 F1 中，B 类表现最弱。类别指标和混淆矩阵可用于评估不同类型错误的损失。

## 关键数字

- Always Teacher  ·  Accuracy 79.45%  ·  F1 0.6595  ·  $0.7852
- BGE + LR .60  ·  Accuracy 78.21%  ·  F1 0.6393  ·  $0.1125
- BGE + LR .68  ·  Accuracy 78.75%  ·  F1 0.6455  ·  $0.1634
- Gemma3 .96  ·  Accuracy 79.25%  ·  F1 0.6561  ·  $0.7997

完整数据见[最终 Test 报告](../test-final/report.md)与[第二阶段成本报告](../phase-2-cost-analysis/report.md)。

# LLM-JIT 报告参考文献

## Related Work（英文报告正文草稿）

Ramírez et al. (2024) use earlier LLM answers to train a local classifier and compare policies for spending a limited teacher-query budget. They vary the initial training set and retraining frequency on an i.i.d. request stream. Nie et al. (2024) learn a cascade and its deferral policy online, evaluate changes in input length and category, and derive a training–inference cost equilibrium in FLOPs. These studies establish that a student can learn from past calls and defer selected requests to a teacher. They motivate a deployment question for a finite stream: how many requests remain when a trained student becomes available? [Ramírez et al.](https://aclanthology.org/2024.findings-acl.704/) · [Nie et al., Appendix C.1](https://arxiv.org/html/2402.04513v2#A3.SS1)

Two results inform how we evaluate that decision. Pecher et al. (2025) show that the number of labels a specialised classifier needs to match a general model varies across tasks. Jitkrittum et al. (2023) show that the value of deferring a prediction depends on how much the downstream model can improve it at the additional inference cost. We therefore measure student quality across label budgets and compare the same student with and without fallback. For AG News and CFPB mortgage complaints, we then use measured GPU time and teacher token usage to estimate cumulative cost from the first request and payback after activation. Reporting both quantities shows whether a finite workload gives a policy enough opportunities to recover its fixed cost. [Pecher et al.](https://aclanthology.org/2025.emnlp-main.9/) · [Jitkrittum et al.](https://papers.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html)

## 研究问题与本文的实证贡献

| 研究问题 | 现有实验怎样回答 |
|---|---|
| RQ1 随着可用 Teacher 标签增加，不同 Student 的独立分类质量如何变化？ | CFPB 比较时间前缀上的 Accuracy 和 Macro-F1，AG News 比较不同标签预算在官方测试子集上的准确率。分别报告已测节点和适用的质量标准。 |
| RQ2 固定 Student 后，置信度回退能净纠正多少错误，需要多少额外 Teacher 调用？ | CFPB 配对统计修复与新增错误。AG News 对同一训练预算比较启用和关闭门控时的全流程准确率及费用。 |
| RQ3 在给定质量要求、价格和总请求数时，哪些预设训练节点和回退策略能收回投入？ | 同时报告从第一条请求计的累计费用、启用时点，以及启用后还需多少请求回本。把业务错误损失作为敏感性分析。 |

**主要发现。** CFPB 的 BGE n9000、阈值 0.68 在模型就绪后约 25 条即可收回固定投入，但第 9,000 个有效标签要到第 9,004 条请求才出现。总流量为 5,000 条时，这项策略全程调用 Teacher。AG News 的 n100 LoRA 在积累 200 条留出样本和 100 条拟合样本后即可启用，三种顺序下均在总第 305–315 条之间回本。两例说明启动所需的历史长度足以改变有限流量下的决策。AG News 的三种顺序共享同一批文章，CFPB 按月份留出，两组实验各用其 Teacher 和价格；跨任务差异无法单独归因于模型架构。自动选择训练时机仍有待验证。[两种工作负载与两种成本起点，联合汇报第 4、6–8 页](https://docs.google.com/presentation/d/1KwYlII2BFclqKqx4RHY6RaYyQrn-TQIIU4cc-96AK_8/edit?usp=sharing) · [CFPB 冻结测试与成本假设](../result/test-final/report.md)

## 文献索引

| 报告要回答的问题 | 优先阅读 | 引用用途 |
|---|---|---|
| 已有工作怎样用历史调用训练 Student？ | 1、2 | 交代在线蒸馏、请求选择和级联推理的先例 |
| RQ1：需要积累多少标签？ | 3 | 说明分类质量随标签预算和任务而变 |
| RQ2：哪些请求值得交回 Teacher？ | 4、5 | 解释门控何时有用，以及怎样理解置信度 |
| RQ3：专门化的投入何时划算？ | 2、6、7 | 对照已有成本目标，引出本文从冷启动与模型就绪两个起点计算的回本曲线 |
| 两个工作负载用了哪些方法与数据？ | 8、9 和 CFPB 官方来源 | 给 LoRA、AG News 四分类和房贷投诉数据提供出处 |

## 最接近本项目的工作

### 1. Cache & Distil: Optimising API Calls to Large Language Models

**Guillem Ramírez、Matthias Lindemann、Alexandra Birch、Ivan Titov · Findings of ACL 2024**

作者让本地 Student 持续学习外部 LLM 对已转发请求的回答，再决定哪些新请求值得调用 LLM。在分类实验中，比较前两类预测分数之差、比较多个模型的分歧，都能帮助选择值得询问的样本。适合在引言首次提出“复用历史调用”时引用。本文的 CFPB 实验进一步固定历史前缀，在后续月份检验独立训练的 Student 能接手多少请求。[本地 PDF](cache-and-distil.pdf) · [论文与 BibTeX](https://aclanthology.org/2024.findings-acl.704/)

**成本与时间假设。** 该文把查询预算定义为 Teacher 调用成本，主实验令每次调用成本为 1。第 5.4 节比较了初始训练集大小和重训频率，指出高频重训明显延长运行时间；报告的查询预算未将这段训练时间折算为部署费用。局限性一节明确给出平稳 i.i.d. 请求流假设。CFPB 的月份留出提供后续时段上的评估，真实突发到达率及在线漂移检测仍需另外建模。[问题定义、实验设置与局限性](https://aclanthology.org/2024.findings-acl.704.pdf)

### 2. Online Cascade Learning for Efficient Inference over Streams

**Lunyiu Nie、Zhimin Ding、Erdong Hu、Christopher Jermaine、Swarat Chaudhuri · ICML 2024**

作者把在线级联建模为模仿学习。请求先经过小模型，必要时转给更强的模型；到达 LLM 的请求还能为前面的模型提供训练样本。适合用来定位本项目的贡献：已有工作会随请求更新模型，而我们的固定训练节点实验可以单独测量“积累到这个节点才训练，要再服务多少条才能收回投入”。[本地 PDF](online-cascade-learning.pdf) · [论文与 BibTeX](https://proceedings.mlr.press/v235/nie24a.html)

## 样本效率与置信度回退

### 3. Comparing Specialised Small and General Large Language Models on Text Classification: 100 Labelled Samples to Achieve Break-Even Performance

**Branislav Pecher、Ivan Srba、Maria Bielikova · EMNLP 2025**

作者在八个文本分类任务上改变标签预算，比较专用小模型与通用大模型。平均约 100 个标注样本即可使部分比较中的小模型追平或超越大模型，但任务差异和重复训练的波动会改变所需样本量。适合解释为什么要报告整条学习曲线。文中 *break-even* 衡量分类表现追平时的标签数；本项目另外衡量计算费用回本时的后续请求数。引用时写明单位。[本地 PDF](specialised-classifiers.pdf) · [论文与 BibTeX](https://aclanthology.org/2025.emnlp-main.9/)

### 4. When Does Confidence-Based Cascade Deferral Suffice?

**Wittawat Jitkrittum 等 · NeurIPS 2023**

论文推导了两级分类器何时应该转交样本。一次转交是否值得，取决于下游模型对这个样本的预期改善，以及额外计算的成本；仅看上游置信度会遗漏两个模型共同犯错的情形。适合在 RQ2 中配合 CFPB 的逐条结果，解释为什么要同时统计 Teacher 修复的错误和它新引入的错误。[本地 PDF](confidence-based-deferral.pdf) · [会议页面](https://papers.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html)

### 5. On Calibration of Modern Neural Networks

**Chuan Guo、Geoff Pleiss、Yu Sun、Kilian Q. Weinberger · ICML 2017**

作者比较模型的预测置信度与实际正确率，发现高置信预测仍可能过度自信，并评估了温度缩放等校准方法。适合解释 AG News 的校准误差（ECE）和 CFPB 的阈值含义：阈值 0.68 是验证集上选出的路由规则，它所对应的正确率需要在保留的样本上测量。[本地 PDF](calibration.pdf) · [论文与 BibTeX](https://proceedings.mlr.press/v70/guo17a.html)

## 推理费用与专用模型

### 6. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance

**Lingjiao Chen、Matei Zaharia、James Zou · Transactions on Machine Learning Research，2024**

FrugalGPT 在预算约束下选择 LLM 级联，先尝试较便宜的服务，再根据回答评分决定是否调用下一层。适合说明为什么要同时画成本和质量。报告可以据此引出自己的成本项：当较便宜的一层需要现场训练时，部署选择还取决于一次性投入和剩余流量。[本地 PDF](frugalgpt.pdf) · [作者公开的期刊版](https://lchen001.github.io/papers/2024_FrugalGPT_TMLR.pdf)

### 7. NoScope: Optimizing Neural Network Queries over Video at Scale

**Daniel Kang、John Emmons、Firas Abuzaid、Peter Bailis、Matei Zaharia · PVLDB，2017**

NoScope 针对特定视频流和目标对象训练专用模型，并通过成本优化器选择级联，使重复查询可以少调用昂贵的参考网络。它为 JIT 的系统动机提供了早期实例。写讨论时可以借用“同一工作负载上的重复使用能够摊薄专门化投入”这一思路，具体回本请求数仍引用本项目的测量。[本地 PDF](noscope.pdf) · [发表版](https://www.vldb.org/pvldb/vol10/p1586-kang.pdf)

## 模型方法与数据来源

### 8. LoRA: Low-Rank Adaptation of Large Language Models

**Edward J. Hu 等 · ICLR 2022**

LoRA 冻结预训练权重，通过可训练的低秩矩阵学习权重更新，减少适配时需训练和保存的参数。适合在方法节首次介绍 Gemma 或 DistilBERT 的 LoRA Student 时引用。两套 Student 的实际训练时长、推理费用和回本点由本项目的硬件计时与请求量决定。[本地 PDF（作者预印本）](lora.pdf) · [会议页面](https://openreview.net/forum?id=nZeVKeeFYf9)

### 9. Character-level Convolutional Networks for Text Classification

**Xiang Zhang、Junbo Zhao、Yann LeCun · NeurIPS 2015**

论文构建了多个文本分类基准，其中 AG’s News 取世界、体育、商业、科技四类新闻，使用标题与描述作为分类材料。实验设置中可用它引用四分类基准的来历；5,000 条回放、三种请求顺序和 Gemini 的结果应归到本项目实验协议。[本地 PDF](ag-news.pdf) · [作者论文页](https://arxiv.org/abs/1509.01626)

**CFPB 房贷投诉另引官方数据源。** 数据库说明可用于交代投诉和公开叙述的来源，历史正文可查 CFPB 官方归档。2024 年房贷筛选、A–E 类别映射和按月划分均属于本项目的数据处理，引用时可与项目协议并列。[CFPB 数据库](https://www.consumerfinance.gov/data-research/consumer-complaints/) · [CFPB 正文归档](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/) · [项目实验设计](../Experiment%20Design.md)

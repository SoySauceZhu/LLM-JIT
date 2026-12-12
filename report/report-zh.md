# 重复分类任务何时值得做即时蒸馏？

## 摘要

当同一个分类函数被反复调用时，大语言模型过去的回答可以用来训练一个更便宜的专用分类器。训练得早，专用模型可能缺少足够的样本；训练得晚，业务可能在收回投入前就结束。本文用美国消费者金融保护局（CFPB）的房贷投诉和 AG News 新闻分类研究这一取舍。我们改变用于训练的历史标签数，让小模型先处理请求，再把低置信度样本交回大模型，并按实际 token 用量和 GPU 时间估算费用。在 11–12 月留作测试的 2,024 条投诉上，BGE 分类器独立处理了 82.31% 的请求，整体准确率较全程使用 DeepSeek 低 0.69 个百分点。回退纠正了 92 条错误，也把 39 条正确预测改错。该策略启用后约需 25 条请求即可回本，但要先经历 9,004 条请求才能取得训练所需的标签。在 AG News 的前 5,000 条请求中，使用 100 个标签训练的门控 LoRA 比全程 Gemini 节省 70.8% 的计算费用，准确率为 90.44%，全程 Gemini 为 90.38%。两个案例表明，判断一项蒸馏策略是否值得部署，需要同时知道它何时能启用，以及启用后还剩多少流量。

## 1　引言

一家处理房贷投诉的机构每天都会读到不同的故事。有的消费者质疑交割时收取的费用，有的希望纠正贷款账户上的错误。每篇正文都需要单独判断，后台执行的却始终是同一个函数：读入投诉，输出五个问题类别之一。让通用大模型（Teacher）逐条回答，可以立即开工。随着请求积累，机构也逐渐拥有一批自己业务中的“正文—分类”样本，可以用来训练专用小模型（Student），降低后续调用费用。

假设有两项业务使用相同的分类器。一项业务已经积累了九千条带标签的投诉，正在考虑是否训练；另一项刚刚启动，预计总共只能收到五千条。即使训练出的分类器只需几十次调用就能收回训练费，两个团队也可能作出完全不同的决定。过去的标签能否直接复用、训练要等多久，都决定了便宜的单次推理最终值多少钱。这是本文所说的即时（just-in-time）蒸馏问题。

我们围绕一个部署决策提出三个问题。**RQ1** 随着 Teacher 标签积累，Student 独立分类的质量如何变化？**RQ2** 固定 Student 后，低置信度回退能净纠正多少错误，又要增加多少 Teacher 调用？**RQ3** 给定可接受的质量、价格和总请求量，哪些预设训练节点与回退策略能在业务结束前收回投入？前两个问题给出第三个问题需要的证据。本文的贡献是对有限请求流的实证比较：在同一项策略上同时测量分类质量与回退代价，并分别从业务第一条请求和模型就绪两个时点计算经济收益。

## 2　相关工作

Ramírez 等的 *Cache & Distil* 已经研究了如何用历史 LLM 回答训练本地分类器，以及有限的 Teacher 调用应该分配给哪些请求 [1]。他们在平稳、独立同分布的请求流上改变初始训练集大小和重训频率；主实验把每次 Teacher 查询计作一个预算单位。Nie 等进一步在线学习模型级联及转交策略，测试输入长度或类别分布改变时的行为，并用浮点运算量推导训练与推理的成本平衡条件 [2]。这些工作为本文提供了起点。我们关注的是一个具体部署量：选定训练节点后，按实际 API 用量和 GPU 耗时计费，一段业务要持续到第几条请求才能省钱？

这个问题涉及两种不同的门槛。Pecher 等比较专用小模型需要多少标签才能追平通用大模型，发现这个数量随分类任务和训练波动而变 [3]。这是以**训练标签数**表示的质量门槛。Jitkrittum 等研究级联分类器的转交决策，指出转交是否有价值，取决于下游模型能改善多少预测以及额外计算的代价 [4]。因此，即使纯 Student 尚未追平 Teacher，它仍可能胜任一部分请求。本文先测量哪些预测值得保留，再以**后续请求数**表示经济上的回本门槛。

## 3　方法与成本模型

**收集 Teacher 监督。** 任务预先定义为从正文 *x* 预测有限类别集合中的一个标签。Teacher 最初处理全部请求，记录其类别预测与 token 用量。扣除留作校准的样本后，前 *n* 个可用于拟合的有效回答组成训练集。训练目标是 Teacher 预测的类别；数据集参考标签用于评价与验证阶段的策略选择。每项候选策略指定 Student 类型、拟合标签数 *n* 和置信度阈值 *τ*。主要策略在预设节点训练一次。CFPB 学习曲线的各个检查点从同一预训练初始化出发，对相应长度的历史前缀独立拟合。

**拟合 Student。** Embedding Student 先用冻结编码器得到向量 φ(*x*)，再拟合多分类逻辑回归，其类别概率为 softmax(*W*φ(*x*) + *b*)。只更新分类器的 *W* 与 *b*，使用 Teacher 标签上的正则化交叉熵。LoRA Student 冻结预训练权重，在注意力的 query、value 投影上学习低秩更新，形式为 *W′ = W₀ + (α/r)BA* [5]。CFPB 生成式 Student 使用原生聊天模板，只对 Teacher 类别字母及随后结束标记计算交叉熵，屏蔽提示词和补齐位置的损失。AG News 使用 DistilBERT 四分类交叉熵，同时更新 LoRA 参数和分类头；head-only 基线仅训练分类头，冻结编码器。

**按置信度路由。** Student 就绪后，先对请求分类。判别式 Student 使用最大的类别概率作为置信度。CFPB 生成式 Student 另做一次前向计算，取首个回答位置的 A–E 五个 logits，在五类之间做 softmax，以最大概率作为置信度 *cS(x)*；保留的 Student 答案仍来自严格解析的生成结果。对于启用后的请求，*cS(x) < τ* 时采用 Teacher 标签，否则采用 Student 标签，相等时保留 Student。CFPB 的最终非法 Student 输出按错误计，只有置信度门控触发时才交给 Teacher，非法本身不强制回退。关闭回退时，所有启用后请求均保留 Student 输出。每次回退计入 Student 推理和 Teacher 调用两部分成本。

**选择并冻结门控。** 在验证数据上比较阈值，在留出 Student 评价前固定部署选择。CFPB 使用验证质量与模型化成本确定工作点，具体条件见实验设置。AG News 在 100 篇门控验证文章上选择 Student 覆盖率最高的阈值，同时要求接受至少 30 篇，且接受部分与 Teacher 的一致率至少为 95%。覆盖率是 Student 保留的请求占比。这项一致率约束针对被接受的验证子集，全流程准确率仍对照数据集参考类别。

**累计部署与服务成本。** 设启用前处理 *a* 条请求，业务总流量为 *H*。留出校准样本和无效 Teacher 标签会使 *a* 大于拟合数 *n*。记第 *i* 条请求的 Teacher 成本为 *tᵢ*，本地服务成本为 *uᵢ*，回退指示量为 *qᵢ*，一次性准备、训练、验证和加载费用为 *F*。启用前均由 Teacher 处理；若业务在启用前结束，只计 Teacher 费用。发生启用时，冷启动累计成本为：

*Cpolicy(H) = Σᵢ₌₁ᵃ tᵢ + F + Σᵢ₌ₐ₊₁ᴴ (uᵢ + qᵢtᵢ)，H > a。*

全程 Teacher 基线为 Σᵢ₌₁ᴴ *tᵢ*。API 成本按逐条输入、输出 token 用量计费，本地成本按占用 GPU 时间与小时单价折算。Gemma 门控服务费包括额外的置信度前向。CFPB 回退复用同一请求的归档 Teacher 答案，未来费用按留出请求的实际本地服务与回退成本估计。训练其他研究候选和重复测试测量的费用不计入单次部署。

**计算回本与错误损失。** 若历史标签已经存在，其收集费是沉没成本；比较未来费用时只收取一次 *F*。用留出请求估计每条净节省 *s = meanᵢ(tᵢ − uᵢ − qᵢtᵢ)*。当 *s > 0* 时，预计回本请求数为 ⌈F/s⌉；非正节省在该模型下没有有限回本点。具有逐条累计回放时，回本位置定义为此后直至观察终点均低于全程 Teacher 成本的首条请求。定价分类错误时，从计算节省中扣除 *λ(Epolicy − ET)*，其中 *E* 为对照参考标签的实际或预计错误数，*λ* 为假设的每次错误损失。

## 4　实验设置

**CFPB 房贷投诉。** 我们从 2024 年公开投诉中得到 12,196 条正文，将消费者所选的问题类型映射为贷款申请、交割、贷后账户管理、还款困难、征信五类 [6]。DeepSeek V4.1 Flash 1017 读取正文，生成 Student 的训练标签；评价准确率时，与 CFPB 记录的类别比较。1–9 月的 9,159 条投诉产生 9,155 个有效 Teacher 标签。我们分别取最早的 100、200、500 个标签，以及从 1,000 到 9,000 的各个千条节点，独立训练 Student。10 月的 1,013 条用于比较学习曲线和选择门控阈值；11–12 月的 2,024 条用于检验固定选择。部署候选包括 BGE-small + LR 和 Gemma 3 270M LoRA，Qwen3 0.6B LoRA 作为纯模型质量对照。[训练与划分](../result/phase-1-results.md) · [冻结测试协议](../result/test-final/report.md)

原始选择使用 0.6633 的验证 Macro-F1 下限，即 Teacher 验证得分减去 0.02。在满足下限的方案中，BGE 阈值 0.60 的模型化成本最低，1,000 标签 Gemma 阈值 0.96 的准确率最高，同分取低成本；BGE 阈值 0.68 作为另一质量与费用工作点。9,000 标签 Gemma 补测的阈值 0.92 则按十月准确率最高、同分取低成本选定。

**AG News 新闻分类。** 输入是新闻标题和简介，目标是世界、体育、商业、科技四类之一 [7]。实验用 Gemini 3.5 Flash 提供标签，比较冻结 MiniLM + LR 和 DistilBERT LoRA。独立学习曲线使用打乱种子为 11、22、33 的三种训练样本到达顺序，在同一批 1,000 条官方测试文章上评分，报告均值与最小值至最大值的范围。其余 AG News 策略和成本比较统一使用打乱种子为 11 的固定请求顺序 [8]。5,000 篇文章的全流程比较还包括仅训练分类头的 DistilBERT 门控基线。LoRA 策略先留出 200 个 Teacher 标签，再用接下来的 100 个标签拟合，最早从第 301 条开始接手，门控按第 3 节规则选择。全流程准确率覆盖从冷启动开始的全部 5,000 条请求，按 AG News 类别评分。[原始实验汇报，第 4–10 页](../resources/ag-news-project-presentation.pdf)

**训练与输入处理。** 两种冻结编码器均输出 384 维向量。CFPB 使用 BGE-small-en-v1.5 与 L2 正则化 LR（C=10、L-BFGS、不设类别权重）。全文按每块 510 个正文 token 划分，将各块归一化 CLS 向量按正文长度加权求和，再次归一化。CFPB 生成式输入超过 3,000 token 时，按共享 SmolLM2-135M-Instruct 分词器保留前 2,000 和末 1,000 token。Gemma 与 Qwen 均在 query、value 投影使用 rank 8、α=16、dropout 0.05，训练三轮，AdamW 学习率 2×10⁻⁴、权重衰减为零、有效 batch=8、训练 seed=42。AG News 冻结 MiniLM-L6-v2，仅拟合 LR；DistilBERT LoRA 使用 query、value 的 rank-8 更新和可训练分类头，训练六轮，AdamW 学习率 10⁻³、batch=8 [8]。

**质量与计费。** 实验衡量 Teacher、Student 独立预测和带门控回退的 Student 的分类质量。CFPB 的 Teacher Agreement 以全部请求为分母，仅在最终输出与 DeepSeek 同为一个有效类别时计入分子，非法输出不算一致且按分类错误计。CFPB 表中的调用数只计留出测试期间交给 Teacher 的请求，AG News 回放则计入启用前的调用。CFPB 另报 Macro-F1，即五类 F1 的等权平均。配对 95% bootstrap 区间对各方案重采样同一批测试投诉，共 2,000 次，seed=42。CFPB 服务阶段按 batch=1、CUDA 同步墙钟计时，Gemma 使用 FP32，BGE 使用 FP16；Gemma 贪心生成每次最多 16 个新 token，每条请求最多尝试两次。三遍测量取平均服务时间，第一遍用于质量统计。

CFPB 按 GPU 每小时 0.50 美元、每百万输入／输出 token 分别为 0.15／0.60 美元计费，主场景假定服务利用率 100%、输入无缓存折扣。AG News 按 A10 活跃时间每小时 1 美元，Gemini 每百万输入／输出 token 分别为 1.50／9.00 美元计费。这些是实验采用的价格假设；本文的美元结果均为模型化费用。

## 5　结果

### 5.1　RQ1　随着标签积累，Student 学到了什么？

在同一批 1,013 条十月投诉上，用前 100 个有效标签训练 BGE + LR，准确率为 61.01%，Gemma LoRA 为 53.31%。仅预测占比最高的贷后管理类就能达到 55.48%。此时 BGE 在交割和征信两类上一条也没答对。为区分“答对多少投诉”“各类别学得怎样”和“复现了多少 Teacher 决策”，图 1 对同一批预测分别计算 Accuracy、Macro-F1 和 Teacher Agreement。

![CFPB 三项验证指标与 AG News 官方测试准确率随拟合标签量的变化](figures/cfpb-learning.png)

*图 1　A–C 为 CFPB 十月验证集。每个点从相应长度的历史前缀独立训练。虚线为 Teacher，B 中的点线为 0.6633 的选型门槛。D 按 AG News 项目汇报第 5 页的曲线重绘，在同一批 1,000 篇官方测试文章上评分。D 中每个点表示在相同拟合标签数下，以三种不同顺序接收训练文章时的平均测试准确率，误差棒两端分别为最低分和最高分。各面板横轴均为有效拟合标签数。[CFPB 学习曲线](../result/phase-1-results.md) · [AG News 项目汇报](https://docs.google.com/presentation/d/1KwYlII2BFclqKqx4RHY6RaYyQrn-TQIIU4cc-96AK_8/edit?usp=sharing)*

三个指标在较大训练规模下仍会分化。Gemma 从 8,000 个标签增至 9,000 个，与 DeepSeek 的一致率由 83.51% 升至 84.30%，准确率却由 74.83% 降至 74.53%，Macro-F1 也由 0.6393 降至 0.6274。Qwen 在 8,000 条时取得三条标准曲线中的最高准确率 77.10%，它的最高 Macro-F1 出现在 7,000 条，为 0.6567。所有纯 Student 都低于预设的验证门槛 0.6633。AG News 上，DistilBERT LoRA 在所测的 50 至 1,000 个拟合标签节点均领先 MiniLM + LR。下一步固定已训练好的 Student，检验将不确定的请求交回 Teacher 后能挽回多少错误。

### 5.2　RQ2　额外调用 Teacher 能纠正多少错误？

![固定 9,000 标签的 CFPB Student，随阈值变化的调用占比及三项验证指标](figures/cfpb-gate-sweep.png)

*图 2　在十月验证集上分别固定 BGE 和 Gemma 的 9,000 标签模型，逐步调高各自的置信度阈值。横轴是由此产生的 Teacher 调用比例。实心标记为 BGE 的 0.60、0.68 和 Gemma 的 0.92。[BGE 阈值扫描](../result/validation/bge-small-en-v1.5-v3-embedding-lr/gate_threshold_metrics.csv) · [Gemma 阈值扫描](../result/validation/gemma3-270m-it-v3-cgtf/threshold_metrics.csv)*

提高阈值会把更多请求交回 DeepSeek，使最终输出更接近 Teacher。随着调用比例继续上升，Accuracy 和 Macro-F1 的增幅逐渐变小。我们在后续两个月检验选定的阈值。表 1 在每个训练规模下配对列出纯 Student 和门控结果。

**表 1　CFPB 留出测试，共 2,024 条投诉。** Teacher 调用数为测试期间交给 DeepSeek 的请求数。DeepSeek 有两条输出无效，自身的一致率为 2,022/2,024。9,000 标签的 Gemma 来自补测，其阈值在十月数据上选定。

| 策略 | 拟合标签 | 阈值 | Accuracy | Macro-F1 | Teacher Agreement | Teacher 调用数 |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek | — | — | 79.45% | 0.6595 | 99.90% | 2,024 |
| BGE + LR | 9,000 | 关闭 | 76.14% | 0.6024 | 86.22% | 0 |
| BGE + LR | 9,000 | 0.60 | 78.21% | 0.6393 | 91.95% | 241 |
| BGE + LR | 9,000 | 0.68 | 78.75% | 0.6455 | 94.07% | 358 |
| Gemma LoRA | 9,000 | 关闭 | 75.05% | 0.6045 | 85.52% | 0 |
| Gemma LoRA | 9,000 | 0.92 | 79.55% | 0.6576 | 98.02% | 712 |
| Gemma LoRA | 1,000 | 关闭 | 67.64% | 0.4912 | 76.63% | 0 |
| Gemma LoRA | 1,000 | 0.96 | 79.25% | 0.6561 | 99.41% | 1,545 |

固定 BGE 后，将阈值从 0.60 提高到 0.68，需要多调用 117 次 Teacher，多答对 11 条。0.68 阈值下仍有 82.31% 的请求由 Student 自行处理，与全程 DeepSeek 的准确率差为 −0.69 个百分点，配对 bootstrap 95% 区间为 [−1.68, +0.30] 个百分点。[原留出测试](../result/test-final/metrics.csv) · [Gemma 补测](../result/test-expanded/gemma-n9000-timed/metrics.csv)

![BGE 和 Gemma 从纯模型到回退策略的逐条纠错瀑布图](figures/cfpb-fallback.png)

*图 3　CFPB 同一批测试请求上的配对纠错。以纯模型答对的条数为起点，先加上 Teacher 纠正的错误，再减去原本正确、回退后出错的条数。[逐条纠错汇总](../result/presentation/figures-13-slide/data/slide-09-fallback-corrections.csv)*

图 3 解释了为什么开启回退后两种模型的排名发生反转。Gemma 原先比 BGE 少答对 22 条。Gemma 的 712 次回退纠正 150 条、改错 59 条，净增 91 条。BGE 的 358 次回退纠正 92 条、改错 39 条，净增 53 条。最终 Gemma 比 BGE 多答对 16 条，Teacher 调用数接近其两倍。Gemma 比全程 DeepSeek 只多答对两条，这个差距也决定了下一节错误成本估算的不确定性。

**AG News。** 表 2 比较全程 Gemini 与两种 DistilBERT 门控 Student [8]。LoRA 使用 100 个拟合标签，在最初 300 次 Gemini 请求后启用，置信度阈值为 0.85。低置信度预测交回 Gemini。Head-only 基线冻结编码器，只训练分类头。

**表 2　AG News 前 5,000 条请求的全流程结果，固定请求顺序 seed 11。** 数据来自原始汇报第 10 页 [8]。费用包括 Teacher 调用、训练与服务，调用数包括初始标签收集。回退在 Student 启用后生效，横线表示不适用。

| 模型／策略 | Fallback | 全流程 Accuracy | Teacher 调用数 | 总费用（美元） |
|---|---|---:|---:|---:|
| Gemini | — | 90.38% | 5,000 | 1.180 |
| DistilBERT LoRA（n=100） | 开启 | 90.44% | 1,374 | 0.345 |
| DistilBERT head-only | 开启 | 89.88% | 1,700 | 0.417 |

门控 LoRA 的准确率为 90.44%，总费用为 0.345 美元；全程 Gemini 为 90.38% 和 1.180 美元。LoRA 节省 0.835 美元，即 70.8%，共调用 Teacher 1,374 次。扣除最初 300 次调用，启用后 4,700 条请求中有 1,074 条回退至 Gemini，其余 77.15% 由 Student 自行处理。准确率高出的 0.06 个百分点对应多答对三条请求。

门控 head-only Student 的准确率为 89.88%，费用为 0.417 美元，Teacher 调用数为 1,700。门控 LoRA 比它高 0.56 个准确率百分点，少调用 326 次 Teacher，费用低 0.072 美元。准确率依据全部 5,000 条请求的 AG News 类别评分；95% 的 Teacher 一致率要求只用于门控接受的验证文章。[原始实验汇报，第 8、10 页](../resources/ag-news-project-presentation.pdf)

### 5.3　RQ3　需要多少未来请求才能回本？错误代价怎样改变选择？

**已有 9,000 个 CFPB 历史标签时。** 假设现在可以训练任一模型，未来请求的计算用量和错误率沿用 11–12 月测试集的估计。BGE 0.68 的固定投入为 0.00303 美元，约需 25 条新增请求回本。Gemma 0.92 的固定投入为 0.586 美元，约需 7,857 条。未来 5,000 条请求中，DeepSeek、BGE 和 Gemma 总费用分别为 0.785、0.163、0.998 美元。未来 10,000 条时，分别为 1.570、0.324、1.411 美元。Gemma 的每条平均服务费用低于 Teacher，但在 5,000 条的规模下，节省还不足以覆盖固定投入。

![CFPB 在已有历史标签时的回本曲线、未来总费用分解及两种未来流量下的错误惩罚敏感性](figures/cfpb-cost-decisions.png)

*图 4　A 为相对全程 Teacher 的累计计算费用节省，标出两种门控策略的回本点。B 将未来 5,000 / 10,000 条的总费用拆成训练部署、本地推理和 Teacher 调用，T、B、G 分别代表 DeepSeek、BGE 0.68、Gemma 0.92。C–D 为两种未来流量下的净收益，高于零表示部署比全程使用 DeepSeek 更有利。[回本数据](../result/presentation/figures-13-slide/data/slide-06-payback-curves.csv) · [成本分解](../result/presentation/figures-13-slide/data/slide-07-cost-components.csv) · [错误损失](../result/presentation/figures-13-slide/data/slide-12-error-loss.csv)*

**给每次分类错误定价。** 设一次错误损失为 λ 美元，ΔE 为相对全程 DeepSeek 预计多出的错误数，则净收益等于计算费用节省减去 λ × ΔE。在未来 5,000 条中，BGE 预计省 0.622 美元、多错 34.6 条，两者在每次错误约 0.018 美元处抵消。Gemma 在同一流量下计算费用多 0.213 美元。它在测试集仅比 DeepSeek 多答对两条，图 4C–D 中 Gemma 的上升斜率对这两个预测很敏感。

**从业务第一条请求算起时。** AG News 回放计入了最初 300 次 Gemini 调用、训练与后续服务费用。在前 5,000 条请求中，门控 LoRA 总费用为 0.345 美元，全程 Gemini 为 1.180 美元，计入前期投入后仍节省 0.835 美元（表 2）。CFPB 的 BGE 则直到第 9,004 条才获得第 9,000 个有效标签。若从零启动且业务总量只有 5,000 条，BGE 策略和全程 DeepSeek 同样花费 0.763 美元。总量为 10,000 条时，只有最后 996 条能进入门控流程，总费用估计为 1.406 美元，对照组为 1.524 美元，节省约 7.7%。[CFPB 冷启动费用](../result/presentation/figures-13-slide/data/slide-07-lifecycle-cost.csv)


## 6　讨论与局限

错误成本分析给每次错误赋予同一损失。实际业务可能更在意某些类别。CFPB 的 BGE 0.68 从验证集到测试集，准确率由 78.58% 升到 78.75%，Macro-F1 却由 0.6856 降到 0.6455。测试集中，贷后管理类约占六成，召回率为 90.70%；交割类召回率只有 23.49%。如果漏分交割投诉会触发高额补救成本，选择阈值时就要单独约束该类错误。验证阶段统一采用的 Macro-F1 门槛也不能代替后续月份的逐类检验。[逐类评估](../result/test-final/report.md)

CFPB 检验十月选定的策略在后续月份的表现，回退时采用归档的 Teacher 回答。AG News 则衡量覆盖 5,000 条请求的完整部署周期，将初始标签收集计入质量和费用评估。模型、Teacher 单价和任务难度都随工作负载改变，跨任务排名无法单独归因于模型架构。费用估计也依赖资源利用率、缓存和未来请求的组成；特别是 CFPB 冷启动回放，把在 10 月选好的阈值当作预设策略，训练耗时计入费用，训练期间新到达的请求量未建模。这些假设限定了冷启动估算的适用范围。

实际服务在某一时刻只能看到已经到达的请求。下一步可以让控制器在每个训练节点选择立即训练、继续等待或沿用 Teacher，再用长度和分布发生变化的请求流检验它。与固定节点比较时，应同时记录累计费用、逐类质量，以及训练投入最终没有收回的比例。这样才能进一步回答未知流量下应如何在线选择训练时机。

## 7　结论

重复分类产生的历史标签可以训练出能接手相当一部分请求的专用模型。决定它是否值得部署，需要把三个量放在同一条时间轴上：取得可用模型所需的历史长度、计入回退后每条请求的实际节省，以及启用时还剩多少次服务机会。CFPB 的两种 9,000 标签模型在回退后的准确率排名反转，代价是不同的 Teacher 调用量。AG News 的门控 LoRA 将总计算费用降低 70.8%，准确率为 90.44%，接近全程 Gemini 的 90.38%。CFPB 的 BGE 则更适合已有充足历史、或预计会持续较久的业务。对于一项只能运行 5,000 条请求、又要等到第 9,004 条才能启用的策略，启用后只需 25 条即可回本，依然改变不了当前的部署决定。

## 参考文献

1. Ramírez, G., Lindemann, M., Birch, A., & Titov, I. (2024). *Cache & Distil: Optimising API Calls to Large Language Models*. Findings of ACL. [论文](https://aclanthology.org/2024.findings-acl.704/)
2. Nie, L., Ding, Z., Hu, E., Jermaine, C., & Chaudhuri, S. (2024). *Online Cascade Learning for Efficient Inference over Streams*. ICML. [论文](https://proceedings.mlr.press/v235/nie24a.html)
3. Pecher, B., Srba, I., & Bielikova, M. (2025). *Comparing Specialised Small and General Large Language Models on Text Classification: 100 Labelled Samples to Achieve Break-Even Performance*. EMNLP. [论文](https://aclanthology.org/2025.emnlp-main.9/)
4. Jitkrittum, W., et al. (2023). *When Does Confidence-Based Cascade Deferral Suffice?* NeurIPS. [论文](https://papers.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html)
5. Hu, E. J., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR. [论文](https://openreview.net/forum?id=nZeVKeeFYf9)
6. Consumer Financial Protection Bureau. *Consumer Complaint Database*. [数据库](https://www.consumerfinance.gov/data-research/consumer-complaints/) · [历史投诉正文归档](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/)
7. Zhang, X., Zhao, J., & LeCun, Y. (2015). *Character-level Convolutional Networks for Text Classification*. NeurIPS. [论文](https://proceedings.neurips.cc/paper_files/paper/2015/file/250cf8b51c773f3f8dc8b4be867a9a02-Paper.pdf)
8. Jin, Y., & Zhu, M. (2026). *Just-in-time compilation for text classification*. CS269 项目汇报，第 3–10 页。[原始 PDF](../resources/ag-news-project-presentation.pdf)

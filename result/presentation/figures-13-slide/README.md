# 13 页 PPT 图表索引

图内使用英文，配色统一为 Gemma 深绿、BGE 蓝、DeepSeek 灰。优先插入 SVG，PNG 用于预览或兼容。`data/` 保存绘图数据和可导入 PPT 的表格数据。SVG 是矢量素材，可用同页 CSV 重建可编辑的 PowerPoint 原生图表。

| PPT 页 | 内容 | 矢量图 | PNG 预览 | 数据 |
|---|---|---|---|---|
| 1 | 封面，使用标题和署名 | — | — | — |
| 2 | Collect → Train → Route，附两条原始 Test 示例 | [SVG](slide-02-routing.svg) | [PNG](slide-02-routing.png) | [示例](data/slide-02-routing-examples.csv) |
| 3 | 数据类别和模型配置，用 PPT 原生文字或表格 | — | — | [五类定义](data/slide-03-cfpb-labels.csv) · [模型参数](data/slide-03-models.csv) |
| 4 | History、Validation、Test 时间划分 | [SVG](slide-04-protocol.svg) | [PNG](slide-04-protocol.png) | [分区](data/slide-04-cohort.csv) · [策略与阈值](data/slide-04-policy-selection.csv) |
| 5 | Gemma 和 BGE 的 Validation 学习曲线，含 Teacher 基准 | [SVG](slide-05-learning-curves.svg) | [PNG](slide-05-learning-curves.png) | [学习曲线](data/slide-05-validation-learning-curves.csv) |
| 6 | 就绪后的回本请求数，含 BGE 前 50 次放大图 | [SVG](slide-06-payback.svg) | [PNG](slide-06-payback.png) | [回本曲线](data/slide-06-payback-curves.csv) |
| 7 | 七个方案在 5,000 和 10,000 条请求的总成本和费用组成 | [SVG](slide-07-total-cost.svg) | [PNG](slide-07-total-cost.png) | [成本组成](data/slide-07-cost-components.csv) |
| 8 | 核心散点图，横轴为 10,000 条总成本，纵轴为 Test 准确率 | [SVG](slide-08-cost-accuracy.svg) | [PNG](slide-08-cost-accuracy.png) | [散点坐标](data/slide-08-cost-accuracy.csv) |
| 9 | Gemma 0.92 与 BGE 0.68 回退纠错瀑布图 | [SVG](slide-09-fallback-corrections.svg) | [PNG](slide-09-fallback-corrections.png) | [纠错计数](data/slide-09-fallback-corrections.csv) |
| 10 | Gemma pure 超参对照，用 PPT 原生表格 | — | — | [配置与 Test 指标](data/slide-10-gemma-configurations.csv) |
| 11 | 总成本、净收益公式和计价假设 | [SVG](slide-11-cost-model.svg) | [PNG](slide-11-cost-model.png) | [计价假设](data/slide-11-assumptions.csv) |
| 12 | 两档请求量下的错误损失敏感性，每图四条策略线 | [SVG](slide-12-error-loss.svg) | [PNG](slide-12-error-loss.png) | [收益和错误差](data/slide-12-error-loss.csv) |
| 13 | 五个方案 + Teacher 的结论，用 PPT 原生表格 | — | — | [六行结论表](data/slide-13-final-comparison.csv) |

第 5 页数据来自 1,013 条 October Validation。第 7–9、10、13 页报告 2,024 条留出 Test 的质量。5,000 和 10,000 条的成本是基于同一批 Test 用量与 GPU 计时的模型化场景。第 6 页的回本仅计计算费用，第 12 页再加上假设的单次错误损失。 [第一阶段报告](../../phase-1-results.md) · [原 Test 报告](../../test-final/report.md) · [Gemma n9000 补测](../../test-expanded/gemma-n9000-timed/report.md)

Google Slides 第 7 页从第 1 条请求开始计算总成本。CFPB 的回顾性成本估算使用切换前的历史 Teacher 用量、切换时的一次性训练和部署成本，以及切换后按留出 Test 估计的单次成本。表中的门控阈值沿用 10 月 Validation 预选值。 [第 7 页总请求成本数据](data/slide-07-lifecycle-cost.csv)

从仓库根目录可重新生成图和 CSV。

```sh
MPLCONFIGDIR=/private/tmp/llm-jit-matplotlib .venv/bin/python code/build_13slide_figures.py
```

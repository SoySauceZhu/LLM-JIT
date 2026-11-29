# LLM-JIT 演示材料

- [PowerPoint 演示](LLM-JIT-Presentation.pptx)为英文，15 页正文与 5 页答辩备用页。历史图表保留嵌入数据工作簿，新增四张 Test 实验图。正文的演讲者备注先显示英文逐字稿，再显示中文讲解和来源。
- [英文逐字稿](english-transcript.md)对应正文 15 页，标有每页开讲时间，目标约 9 分 30 秒。
- [PDF 演示版](LLM-JIT-Presentation.pdf)：同一内容与布局生成的固定版式，适合直接预览或投屏。
- [中文讲解稿 PDF](presentation-guide.pdf)与 [Markdown](presentation-guide.md)：逐页说明读图方法、结论和条件，附关键数字速查。

视觉风格参考 `CS269-JIT-Classification.pdf`。第 1–11 页介绍实验设计和 Validation 结果，第 12–15 页介绍 [最终 Test 报告](../test-final/report.md) 的质量对比、5,000 条费用外推、回本和错误损失。第 20 页用于回答关于类别表现和 Teacher 回退错误的问题。

主成本场景为 GPU 实例 $0.50/小时、服务占用率 100%、Teacher 输入无缓存，每个 Student 就绪后处理 5,000 条未来请求。第 6 页给出同型号 Quadro RTX 6000 整机的定价依据。centron 税前报价折算约 $0.46/小时，向上取整为主场景，Akamai 同配置 $1.50/小时用于高价情景。GPU 报价核对于 2026 年 11 月 29 日，汇率和 Teacher 价格采用 11 月 27 日快照。模型和阈值在 1,013 条 Validation 样本上选定，再在 2,024 条时间留出 Test 样本上评价。

PDF 使用与 PPTX 相同的内容和坐标独立渲染，并非 PowerPoint 导出的页面。当前环境无法访问 PowerPoint 界面，因此尚未核验 PowerPoint 实际打开后的字体与图表布局。正式演示可使用 PDF；如需编辑后展示，请在本机 PowerPoint 中确认排版。

## 复现

在仓库根目录运行。更新脚本以提交 `80d5670` 中的 Validation 版 PPTX 和布局为底稿，读取已归档的 Test 数据和图片。

```bash
python3 code/update_presentation_for_test.py
swift -module-cache-path /private/tmp/llm-jit-pre/swift-cache \
  code/render_presentation.swift "$PWD"
```

`presentation-data.json` 保存同一份布局与图表源数据。修改演示内容时编辑构建脚本后重新生成；手工修改 PPTX 不会自动同步 PDF 或讲解稿。

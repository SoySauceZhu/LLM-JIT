# LLM-JIT 演示材料

- [PowerPoint 演示](LLM-JIT-Presentation.pptx)：英文，13 页正文与 4 页答辩备用页，建议正文约 15 分钟。15 个原生图表附嵌入数据工作簿，文字与表格可编辑，每页备注含中文讲解和来源。
- [PDF 演示版](LLM-JIT-Presentation.pdf)：同一内容与布局生成的固定版式，适合直接预览或投屏。
- [中文讲解稿 PDF](presentation-guide.pdf)与 [Markdown](presentation-guide.md)：逐页说明读图方法、结论和条件，附关键数字速查。

参考 `CS269-JIT-Classification.pdf` 的视觉风格；本演示的模型、数据、评价和费用均来自 [综合报告](../project-report.md)。参考稿中的 AG News、Gemini、三种请求顺序和独立门控校准规则不属于本次实验。

主成本场景为 GPU 实例 $0.50/小时、服务占用率 100%、Teacher 输入无缓存，每个 Student 就绪后处理 5,000 条未来请求。价格快照为 2026 年 11 月 27 日。模型与阈值来自同一 1,013 条验证集回顾性选择；Student 的独立 Test 评估尚未完成。

PDF 使用与 PPTX 相同的内容和坐标独立渲染，并非 PowerPoint 导出的页面。当前环境无法访问 PowerPoint 界面，因此尚未核验 PowerPoint 实际打开后的字体与图表布局。正式演示可使用 PDF；如需编辑后展示，请在本机 PowerPoint 中确认排版。

## 复现

在仓库根目录运行，Python 需要 `openpyxl`。不会重新训练或调用 Teacher API。

```bash
python3 code/build_presentation.py
swift -module-cache-path /private/tmp/llm-jit-pre/swift-cache \
  code/render_presentation.swift "$PWD"
```

`presentation-data.json` 保存同一份布局与图表源数据。修改演示内容时编辑构建脚本后重新生成；手工修改 PPTX 不会自动同步 PDF 或讲解稿。

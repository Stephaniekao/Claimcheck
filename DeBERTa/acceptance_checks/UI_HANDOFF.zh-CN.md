# 给 UI 负责人的检查清单

已完成真实 seed 1 的后端开发检查；不要把这些合成案例作为最终 AC1/AC2 盲测。

1. 确认展示机器能访问原 seed 1 的整个 checkpoint 文件夹，并使用它自己的保存设置。检查页面实际显示 DeBERTa seed 1，没有自动退回 baseline。CSV 分数文件不是权重。
2. 打开 Show technical details，逐条确认支持概率和理由可见；检查顶部数量统计、Unsupported 警告、原答案位置和原文高亮。
3. 用开发示例演示：claim 为 Atlas Corp.'s revenue in 2024 was $20 billion.，原文为 Atlas Corp.'s revenue in 2024 was $20,000 million.。当前粘贴文本/RAGBench 设置下，真实模型返回 Supported。
4. 证据输入为空时，建议提示补充原文并停止检查。现有真实后端会返回 Unsupported；这次没有改 UI 源码。可在提交按钮分支增加“证据不能为空”的输入检查，不必改模型权重或阈值。
5. 从实际 UI 下载 record of this check，同时把当时输入的完整原文保存为 UTF-8 文本。现有导出记录里的 source 主要是来源名称，不能代替全文。

不需要 GPU 的逐字引用检查：

    python DeBERTa/acceptance_checks/check_quote_exactness.py --record check.json --source original_source.txt --output quote_audit.json

检查器只验证引用是否为原文中的精确字符串；找不到的引用不能通过。没有引用会单独标为 NOT_VERIFIED_NO_QUOTES。
这不判断引用是否足以支持结论。不要把模型选中的候选证据称为内部推理或因果解释。

最后仍需实际网页确认：空输入提示、标签统计、警告横幅、分数显示、高亮定位和导出文件。
没有运行保留盲测、正式测试集或用户研究，没有自动修改或推送 UI。

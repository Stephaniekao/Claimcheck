# 收尾工具：不含报告/PPT正文，不生成真人或盲测结果

## 已完成的代码工作

- 三方法保存预测的 PR 补充统计在 Evaluation/deberta_pr_supplement/results。
- 真实 seed 1 的 AC3/AC5、引用和拆分器开发检查在上一级 results。
- 本目录提供 AC1/AC2/AC3 自动打分、FinanceBench 材料检查和 Person-with-AI 排程/汇总。
- 这些工具的自测使用明确的人工测试夹具，不是实际验收或真人研究。

## Wan Chi：准备和核对材料

1. 私下准备 3 条未用于开发的验收回答，植入 10 个错误：数字、期间、公司、部门、无依据结论，各 2 个。每个错误单独一条 claim。
2. 另选并核对 2 条完全正确的 FinanceBench 回答。
3. 填写 showcase_manifest.template.json：把每条原文、完整回答、全部 claim 的文字/序号、人工标签，以及错误类型和相关证据放进去。标注用相关证据不得作为新增模型输入。
4. 另准备 8 条普通开发案例供人机走查：A/B 各 4 条，每组 2 对 2 错，人工核对，不能使用上述保留盲测。
5. FinanceBench 147 项若仍计划评估，先整理 source 和 claim-level 人工标签，使用 check_financebench_ready.py 检查。下载数据不等于标注准备完成。

填好的盲测/真人材料放本地 private/，不要提交 GitHub。

## Sharon：实际 UI 和记录采集

1. 确认实际运行 seed 1 及其保存设置；不要误以为上传的 CSV 是模型权重。
2. 检查空证据输入提示、分数显示、理由、统计、警告和高亮。
3. 用开发例子联调；材料冻结后才正式跑 AC1/AC2，导出每条 answer 的 record JSON。不要用保留盲测反复修改系统。
4. 组织少量真人走查，获得同意，用 P01/P02 等匿名编号，不收集姓名和联系方式。
5. 工作台提供 source-only 和 with-labels 两种模式。关闭 reference/gold 标签；source-only 同时隐藏分数和高亮。
6. 每个任务使用不同的单条 claim。记录真实判断和耗时，可使用独立计时。多 claim 回答中的累计计时不能直接逐条相加。

分工是待团队确认的建议；Chengyuan 仍负责模型访问、脚本和结果核验，不代表已经完成真人研究。

## 正式验收自动计分

先由材料准备人核对源文和标注，在运行 UI 之前冻结：

    python grade_showcase.py --manifest private/showcase.json --freeze private/showcase_frozen.json

把 5 份 UI 导出放 private/records，再运行：

    python grade_showcase.py --manifest private/showcase.json --frozen private/showcase_frozen.json --records-dir private/records --output private/acceptance_result.json

AC1 统计 Unsupported 或 Uncertain，至少 9/10，且有逐字匹配、与预先人工标注相关的证据。
AC2 合计最多 1 条 Unsupported，Uncertain 不超过三分之一。
材料不齐、claim 对不齐、未确认相关性会显示 INCOMPLETE/PENDING，不会填成通过。
脚本不能验证先前是否真的盲测、人工标签是否正确，也不能代替 Ishan 验收。

## Person-with-AI：建议的小规模流程

这是建议方案，不是宣称合同规定必须几人几题：2–3 位参与者，每人约 10–15 分钟；本工具默认 8 个单 claim 任务，4 个只看原文，4 个看原文加 AI。
每人不重复同一案例。P01 先做 A/source-only 再 B/AI；P02 先做 A/AI 再 B/source-only，平衡任务与顺序。
先按长度、难度和对错比例选案例，再看 AI 输出；不要只挑 AI 答对的案例。没有改善也是可以如实记录的结果。
若用同学代替金融分析师，只报告探索性走查，不声称代表真实分析师。

先填 study_cases.template.json，主持人保管 gold，参与者看不到：

    python person_with_ai.py plan --cases private/study_cases.json --participants P01 P02 --output private/assignments.csv

participants.template.csv 只记录匿名编号、是否同意、是否退出。
observations.template.csv 初始没有任何回答；真实采集后再填。不要预填答案、成绩或耗时。

    python person_with_ai.py analyze --cases private/study_cases.json --assignments private/assignments.csv --participants private/participants.csv --observations private/observations.csv --output private/study_result.json

输出各人两种条件的判断正确率、中位耗时及差异。Uncertain 单列，严格正确率按与人工 gold 一致计算。
没有真人数据时状态为 NOT_RUN，不会生成“用户测试已完成”。
小样本不作显著性/普遍有效性结论。无需为了得到更好结果重训模型。
按照你们已有记录处理承诺，私人记录不进仓库，并在最终成绩后规定期限内删除。

## 自测（不读取真实测试集）

    python -B -m unittest -v test_closeout_tools

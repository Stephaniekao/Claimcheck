# AC 开发预检：真实 seed 1

范围：20 个事先固定的合成开发案例；原冻结 seed 1；原保存阈值；真实 RTX 3090 推理。
没有训练、拟合阈值、增加标准化、读取官方数据集或盲测答案，也没有改动模型或 UI 源码。
代码与 GitHub 已核对版本一致，具体版本和实际执行文件指纹见 provenance_before.json。
这是开发检查，不代替最终签署合同、Ishan 的现场验收或独立测试成绩。

| 检查 | 本次结果 | 含义 |
| --- | --- | --- |
| 引用检查器及拆分器单元检查 | 19 项通过 | 包括拒绝伪造引用、数字改写、空引用以及原答案字符位置检查 |
| 真实模型加载 | PASS，CUDA / RTX 3090 | 实际加载原 seed 1，不是替身模型，也没有退回 baseline |
| AC3 引用逐字一致 | 19 段引用，0 个不匹配 | 仅证明逐字来自原文，不证明引用相关性或解释忠实性 |
| 独立 UI 导出引用检查 CLI | PASS | 样例来自 UI 后端导出函数，可用于现场导出的实际 JSON |
| 后端标签与直接模型调用 | 一致 | 使用相同的保存温度和阈值 |
| 多窗口最高分 | 3 个窗口，返回值等于最高分 | 原聚合逻辑正常 |
| AC5 合同示例 | Supported | 20 billion 与 20,000 million 没有因格式差异被判 Unsupported |
| 其余等值格式，连同合同示例 | 10/10 为 Supported | 包含逗号、小数位、billion/million/thousand、百分数和负数括号 |
| 真正错误的对照 | 5/5 为 Unsupported | 数字、年份、公司、部门范围和量级；仅这些简单合成例子 |
| 源码和模型完整性 | 前后指纹一致 | 未修改发布权重、设置、现有 UI 或队友代码 |

## 必须保留的限制

1. 上述主结果使用 UI 对粘贴文本实际采用的 RAGBench seed 1 设置：temperature=0.95，阈值约 0.2597。没有根据结果改选设置。
2. 作为预先声明的附加敏感性检查，同一份分数套用 Inserted seed 1 的既有设置（temperature=0.65，阈值约 0.8956），10 个等值格式里有 1 个变成 Unsupported：1.2345 billion 对 1,234.50 million。另一个 Unicode/两行证据技术例子也变成 Unsupported。它们在粘贴文本的实际设置下均为 Supported。
3. 空证据没有伪造引用，引用状态是 NOT_VERIFIED_NO_QUOTES；但当前 DeBERTa 后端标签为 Unsupported。建议 UI 在证据为空时提示补充原文并暂停检查；没有擅自替队友改这一行为。
4. 代码仍未实现一个独立的数字标准化预处理步骤。这里证明这些案例的行为通过，不能据此声称已实现确定性标准化或所有数值格式都可靠。
5. AC1/AC2 的保留盲测、完整 FinanceBench、人机用户测试和网页视觉验收均未运行。

## 逐案例结果

| 案例 | 类别 | 粘贴文本实际标签 | 支持概率 | Inserted 阈值附加检查 | 引用 |
| --- | --- | --- | --- | --- | --- |
| same_billion | same_format_control | Supported | 0.9987 | Supported | PASS |
| same_million | same_format_control | Supported | 0.9984 | Supported | PASS |
| contract_billion_to_million | ac5_contract_example | Supported | 0.9486 | Supported | PASS |
| million_to_billion | equivalent_format | Supported | 0.9698 | Supported | PASS |
| thousand_to_million | equivalent_format | Supported | 0.9906 | Supported | PASS |
| comma_separator | equivalent_format | Supported | 0.9983 | Supported | PASS |
| trailing_decimal_zero | equivalent_format | Supported | 0.9969 | Supported | PASS |
| decimal_billion_to_million | equivalent_format | Supported | 0.9813 | Supported | PASS |
| percentage_format | equivalent_format | Supported | 0.9896 | Supported | PASS |
| negative_parentheses | equivalent_format | Supported | 0.9980 | Supported | PASS |
| currency_and_scale | equivalent_format | Supported | 0.9397 | Supported | PASS |
| fractional_scale | equivalent_format | Supported | 0.7591 | Unsupported | PASS |
| wrong_amount | genuine_error_control | Unsupported | 0.0035 | Unsupported | PASS |
| wrong_year | genuine_error_control | Unsupported | 0.0037 | Unsupported | PASS |
| wrong_company | genuine_error_control | Unsupported | 0.0073 | Unsupported | PASS |
| wrong_scope | genuine_error_control | Unsupported | 0.0123 | Unsupported | PASS |
| wrong_scale | genuine_error_control | Unsupported | 0.0669 | Unsupported | PASS |
| unicode_quote_trace | technical_trace | Supported | 0.5530 | Unsupported | PASS |
| long_source_windows | technical_trace | Supported | 0.9983 | Supported | PASS |
| no_evidence | empty_source_behavior | Unsupported | 0.0025 | Unsupported | NOT_VERIFIED_NO_QUOTES |

完整 claim、原文、选中证据见 case_results.csv 和 results.json。
ui_records_with_original_sources.json 保存原文与 UI 后端输出，方便人工复核。

模型推理连同加载、校验与全部检查耗时约 38.8 秒。
未对网页控件、颜色、警告横幅、下载按钮或部署机器进行视觉验收。

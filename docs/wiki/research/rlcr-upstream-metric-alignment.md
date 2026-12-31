# RLCR 上游指标实现与 Cygnus 的对齐核对

核对日期：2026-12-11。

范围：只核对上游原始源码与本仓库实现；不把两个协议的数字直接解释为模型优劣。没有启动训练、没有修改固定 T10 运行。

## 固定来源

上游仓库：`https://github.com/damanimehul/RLCR`

固定 revision：`be2624b1753d738b9552df4dd6d50ac33b3668ee`（2025-08-20）。

| 主题 | 上游源码 | 永久链接 |
|---|---|---|
| AUROC、Brier、ECE | `eval/eval_utils.py` | [L74-L100](https://github.com/damanimehul/RLCR/blob/be2624b1753d738b9552df4dd6d50ac33b3668ee/eval/eval_utils.py#L74-L100) |
| 评测 confidence 提取 | `eval/check_functions.py` | [L8-L38](https://github.com/damanimehul/RLCR/blob/be2624b1753d738b9552df4dd6d50ac33b3668ee/eval/check_functions.py#L8-L38) |
| 评测 correctness | `eval/check_functions.py` | [L41-L71](https://github.com/damanimehul/RLCR/blob/be2624b1753d738b9552df4dd6d50ac33b3668ee/eval/check_functions.py#L41-L71) |
| 指标聚合 | `eval/check_functions.py` | [L93-L158](https://github.com/damanimehul/RLCR/blob/be2624b1753d738b9552df4dd6d50ac33b3668ee/eval/check_functions.py#L93-L158) |
| 答案与置信度 reask | `evaluation.py` | [L101-L125](https://github.com/damanimehul/RLCR/blob/be2624b1753d738b9552df4dd6d50ac33b3668ee/evaluation.py#L101-L125)、[L197-L221](https://github.com/damanimehul/RLCR/blob/be2624b1753d738b9552df4dd6d50ac33b3668ee/evaluation.py#L197-L221) |
| 默认解码 | `eval/eval_args.py` | [L17-L34](https://github.com/damanimehul/RLCR/blob/be2624b1753d738b9552df4dd6d50ac33b3668ee/eval/eval_args.py#L17-L34) |
| Math 模型配置 | `eval_configs/Math-models/big-math-digits.json` | [配置](https://github.com/damanimehul/RLCR/blob/be2624b1753d738b9552df4dd6d50ac33b3668ee/eval_configs/Math-models/big-math-digits.json) |
| 训练 format 与 correctness | `reward_fns.py` | [L28-L86](https://github.com/damanimehul/RLCR/blob/be2624b1753d738b9552df4dd6d50ac33b3668ee/reward_fns.py#L28-L86) |

本地实现：`cygnus/reward/calibration.py`、`cygnus/reward/entry.py`、`cygnus/reward/rules.py`、`cygnus/adapters/eval.py`、`cygnus/adapters/health.py`。

## 结论

**指标公式的核心部分基本对齐；样本构造、correctness 标签和 health 协议没有完全对齐。**

因此：

1. 不能把 T10 health 数值直接与论文表中的数值比较。
2. 即使 `PaperEvaluation` 与上游接近，也必须对同一批保存的 response 重算并逐条对照，才能确认实现等价。
3. health 的“Accuracy”包含训练 format gate；上游评测的 correctness 不包含这个 gate。这个差异必须在 health 报告中单列。

## 逐项对照

| 项目 | RLCR 上游评测 | Cygnus health | 对齐判断 |
|---|---|---|---|
| AUROC | `roc_curve(correctness, confidence)` + `auc(fpr,tpr)` | 手写 Mann–Whitney rank sum；tie 记半分 | 公式预期等价；需要 fixture 验证 sklearn 与本地实现的边界行为 |
| Brier | `mean((confidence-correctness)^2)` | 同一公式 | 公式对齐 |
| ECE | 10 个等宽档；`[-inf,0.1,...,0.9,+inf]`；`np.digitize - 1` | 同边界；`bisect_right - 1` | 公式预期对齐；需要测试 0、1 与每个边界 |
| 指标样本粒度 | `questions × n rollouts` flatten 后一次性计算 | 500 题 × 4 rollouts 一次性计算 | 公式粒度相同；题数与采样数不同 |
| 默认生成 | `n=1`、temperature 0、seed 42、max tokens 4096 | temperature 0.7、seed 43、每题 4 个 rollout、max tokens 4096 | **不对齐** |
| 数据集 | Big-Math-Digits test，默认不截断 | test 前 500 题 | **不对齐**；health 不是全量 test |
| format gate | `gen_correctness_reward` 不调用 `format_reward` | `RewardEntry._reward_for` 在 format 无效时强制 `outcome=0` | **不对齐** |
| 答案提取 | 最后一个 `<answer>`；缺答案时空字符串 | 最后一个 `<answer>`；但只在 format 有效时判分 | 提取规则相同，纳入规则不同 |
| 数学判分 | `math_verify.verify`；失败后再做 normalized exact match | 只做 `math_verify.verify` | **health 不对齐** |
| 缺答案 reask | Math 配置启用 `ans_at_end`；temperature 0、50 tokens；把答案标签补回原文 | 没有 answer reask | **不对齐** |
| confidence reask | 启用 `confidence_at_end`；temperature 0、20 tokens | 有一次 greedy reask | 基本对齐 |
| confidence reask 生成参数 | `confidence_at_end` 分支的 `verb_sampling_params` 没有传 seed | 同样未在打分段 sampling params 传 seed | 基本对齐；不能假定跨进程逐 token 可复现 |
| 无法解析 confidence | `confidence_extractor` 返回 `(0,0.0)`；仍进入指标数组 | health 最终 impute 同组有效置信度均值；全组无有效值用 0.5；imputed 样本进入指标 | **不对齐** |
| confidence 数值转换 | `[0,1]` 保持；`(1,100]` 除以 100；无法解析用 0 | 同一数值转换；失败后先 reask，再 impute | 转换对齐，失败处理不对齐 |
| 格式遵循字段 | 只表示 confidence 可解析，不表示 solve format | `format` 表示 solve format | 不可混用 |
| 长度 | `len(response)`，字符数 | token 数 | **不对齐** |
| Accuracy | `pass@1` | rollout outcome 的均值 | `n=1` 时同为均值；但 correctness 规则与生成协议仍不同 |

## 关键差异 1：训练规则不等于上游评测规则

上游有两条不同路径：

- 训练：`accuracy_reward(format_pattern, ...)` 调用 `format_reward`；format 失败时正确性为 0。
- 评测：`gen_correctness_reward(completions, answer)` 不调用 `format_reward`。即使 solve format 不符合训练标签顺序，也提取最后一个 answer 标签并判分。

Cygnus `RewardEntry` 是训练奖励入口，health 直接复用该入口。因此 health 把训练 format gate 带进了评测指标。

在 T10 已保存的训练诊断上，这个差异不是理论上可忽略的：

| 训练 step | 原始 outcome Accuracy | format-valid rollout 内的 Accuracy | 原始 AUROC | 只保留 format-valid rollout 的 AUROC |
|---:|---:|---:|---:|---:|
| 1 | 0.2271 | 0.4370 | 0.5637 | 0.5941 |
| 10 | 0.3467 | 0.3960 | 0.5859 | 0.5948 |
| 20 | 0.4258 | 0.4334 | 0.6009 | 0.5955 |
| 50 | 0.5728 | 0.5810 | 0.6934 | 0.6859 |
| 70 | 0.7329 | 0.7423 | 0.6611 | 0.6508 |

这是**训练 batch 的代理分析，不是 health step 0–70 的重算**。health 没有保存逐样本 outcome 与 format。上述数字不能用于改写 health 结果，也不能证明 exact-match fallback 的影响量。

它说明：如果目标是“与上游论文数字可比”，至少要同时报告：

- 训练规则 outcome（format gate 开启）；
- 上游评测规则 outcome（不做 format gate，含 exact-match fallback）；
- format-valid 子集的校准指标及其样本数；
- 有 answer reask 和无 answer reask 的结果。

## 关键差异 2：health 与论文评测的输入分布不同

固定 T10 的实际 health 配置：500 题、4 rollouts、temperature 0.7、seed 43。

上游默认：test 全量、每题 1 rollout、temperature 0、seed 42。Big-Math-Digits 配置没有覆盖这些默认值。

因此 health 的 AUROC 受采样、题目子集和 confidence 来源共同影响，不是上游指标的直接复现。

此外，T10 health 的 500 个 question 中有 25 个与 train question 字符串重复。health 应称为“固定健康切片”，不能称为严格 held-out test。

## 最小同输入复算实验

不需要先训练新模型。保存一批原始 solve response、gold answer、confidence/reask 文本，然后只替换评测适配器：

1. **统一 response**：所有规则读取完全相同的字符串，不重新生成。
2. **规则 A：上游**：不做 format gate；`math-verify` 失败后 exact match；无有效 confidence 时取 0。
3. **规则 B：当前 health**：format gate；只用 math-verify；无有效 confidence 时按组 impute。
4. **规则 C：隔离变量**：分别只改 format gate、只改 exact-match fallback、只改 imputation。
5. 输出每种规则的 Accuracy、AUROC、Brier、ECE、n、parse failure、翻转标签数。
6. 用上游公开的 per-example evaluation outputs 做 golden fixture，验证标签和 confidence 数组逐条一致。

这一步可以把“协议不同”与“模型不同”分开。不能通过统一重算来替代同框架重训对比组；它只证明指标实现的对齐程度。

## 对 T10 判据的影响

- T10 health 的 AUROC 是**本仓库 health 协议**的结果。step 0 和 step 10 低于 0.6，严格判据已经失败。
- 用上游协议重算若得到不同数值，应作为新命名的补充指标报告，不能追溯覆盖原 health 记录。
- 后续八集评测必须分别标明“上游论文协议”和“health 协议”，不能合并成一个 Accuracy。
- 与 RLCR/GRPO 的模型优劣结论仍要求同一框架、同一数据、同一步数、同一评测协议。

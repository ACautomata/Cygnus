---
type: explanation
title: 论文启发与 Cygnus 改进索引
description: 将相关论文转成可证伪的 Cygnus 实验候选，并标明现有证据、目标冲突和最低验收要求。
tags: [hypotheses, experiment-design, rlcr, calibration, grpo]
---

# 论文启发与 Cygnus 改进索引

本页把论文转成实验候选。优先级依据是与当前问题的贴合程度、已有设施和能否单因素验证。它不是收益承诺，也不代替 issue 的预注册和 Lean 证明义务。

## 证据标签

| 标签 | 含义 |
| --- | --- |
| 论文经验 | 原论文在其指定模型、数据和协议中报告的结果 |
| 论文理论 | 原论文在明确假设下给出的静态或总体结论，不是 Cygnus Lean 结果 |
| 项目证据 | 当前仓库已有 Lean、精确复算或真实训练诊断，按链接原文的范围解释 |
| 待检验 | 本页提出的 Cygnus 假设，未运行新训练，也未新增证明 |

所有“待检验”条目的初始数学状态都是 `hypothesis`。若后续把某种 baseline、loss 或 ratio 的性质作为已证明结论交付，需按 `docs/agents/gradient-policy-formalization.md` 登记 claim、完成 Lean 证明和公理审计。真实训练收益仍需实验。

## 优先实验候选

| ID | 假设与最小改动 | 直接依据 | 主要判据 | 证伪或中止条件 | 状态 |
| --- | --- | --- | --- | --- | --- |
| I01 | 固定同一 solve segment，仅改变 scoring 目标。比较纯 Brier 与 ORCE 风格排序偏好，不与 solve loss 捆绑 | P09、ADR-0008 | held-out AUROC、ties、Brier、accuracy | AUROC 不升，或 Brier/accuracy 越过预注册保护线 | 待检验 |
| I02 | 将 scoring loss mask 独立为 0 或非零，比较 scoring-only 与 `L_solve+λL_scoring` | P09、P10、P22、ADR-0008 | 双路径 AUROC、Brier、常规 accuracy、有效 token | 只看 scoring mask 变化就出现常规 accuracy 退化，停止归因于“答案已冻结” | 待检验 |
| I03 | 在同一打分组中比较 self-inclusive 与 LOO baseline，其余公式不变 | P15、#125 T4/T5 | 非零 advantage 比例、梯度代理偏差、AUROC、Brier | 定义前提被异步或相关样本破坏，或真实训练没有收益 | 待检验 |
| I04 | 把段类型和奖励全同原因分开诊断，再决定是否试验过滤或零方差 advantage | P17、P18、P24、ADR-0008 | 有效组比例、过滤率、额外生成量、AUROC、Brier | 固定计算预算下无收益，或过滤改变题目/格式分布 | 待检验 |
| I05 | 先保存 policy lag 与 engine mismatch 诊断，再比较固定 TIS 和刷新策略 | P20、P21、#133 | ESS、ratio 尾部、leak 代理、刷新次数、吞吐、accuracy | 只有 aggregate ratio 均值，无法区分失配来源 | 待检验 |
| I06 | 在 paper 与 bimodal 双臂上增加难度分层和低置信危害指标 | P01、ADR-0007 | 难度分层 accuracy、低置信分桶准确率、Unknown 率 | 双峰低置信危害区扩大或 accuracy 越过中止线 | 待检验 |
| I07 | 对同一解题段做多次 rubric 打分并聚合，测量相关性而非假设独立 | P12、T10 | AUROC、ties、Brier、打分相关性、成本 | 收益不超出生成成本预算，或高一致错误增加 | 待检验 |
| I08 | 固定等宽 ECE 主口径，增加等量分箱和 SmoothECE 敏感性报告 | P07、P08 | 方法排序稳定性、bin 样本数、signed bias | 排序随口径变化时，不宣称校准改善 | 待检验 |
| I09 | 保持两类独立训练行，只比较配对共享 advantage 与分段 advantage | P23、ADR-0008 | AUROC、Brier、常规 accuracy、分段 advantage 与梯度 | 分离 advantage 无收益，或常规 accuracy 越过保护线 | 待检验 |

I01、I02 和 I09 最接近 ADR-0008 的现有实现方向。I03 对应 #125 已确认的原型问题。I05 是异步 #133 的前置诊断。排序只表示建议的实验顺序，不表示预期效果大小。

## 各项实验设计

### I01. 分离概率刻度与错误排序

ORCE 的主要启发不是“Spearman 比 Brier 好”。它说明固定答案后可以把排序目标放在 scoring 阶段。ORCE 的总体目标还是题目级可靠性，不能直接当作答案级正确概率。

最小设计使用同一批保存解题段和相同 outcome。A 臂沿用纯 Brier。B 臂只把 scoring 目标换成排序偏好。两臂使用相同 base、数据和请求 prompt。训练步数与生成预算分别匹配并各自报告，不能同时声称两者相同。评测同时报告 AUROC、Brier、ECE、ties 和 coverage-risk 曲线。

若 B 臂 AUROC 上升而 Brier 明显变差，结论应写成“排序与概率刻度存在权衡”。不能用 post-hoc 单调变换后的 Brier 代替原始训练输出，除非另列 calibrated split 和独立 test。

### I02. 验证共享权重下的 scoring-only 更新

ConfTuner 只在置信度位置计算 loss。Rewarding Doubt 进一步固定 `(q,a)`，再用单独生成的置信度序列执行 PPO 更新。两者都没有冻结共享权重，也都使用不同于 ADR-0008 的目标。Cygnus 因此需要三个条件，而不是两个：

1. solve loss 正常、scoring loss 为 0。
2. solve loss 为 0、scoring loss 正常。
3. ADR-0008 的联合损失。

每个条件使用同一 rollout 记录。报告两类段的有效 token、old logprob、advantage 和梯度证据。常规解题路径用独立 retained-capability 评测，不能用训练 reward 代替。

### I03. 先对齐 RLOO 的定义前提

#125 已给出 self-inclusive 基线的有限环境反例和 LOO 结果。外部 RLOO 论文要求同 prompt 独立 on-policy 样本。实际 scoring rollout 若共享 solve segment、使用旧权重或混入无效段，就不自动满足这些前提。

因此先在冻结 rollout 上重算 baseline 和 score-function 代理，再进入训练。报告哪些组含同一 solve segment，哪些组共享 outcome，以及 mask 如何进入 baseline。若实现不再是原公式，应使用新名称并登记差异。

### I04. 不把零优势都当作无效样本

DAPO 的全对/全错过滤针对答案正确性。打分组还可能因为相同 confidence、相同 Brier reward 或格式失败而零优势。这些原因需要不同处理。

先增加分组原因统计。若试验过滤，只过滤预注册定义的零有效梯度组，并保留所有无效段的审计行。对照使用相同总生成预算，而不只使用相同 optimizer step。若过滤后训练题分布改变，需另做 reweight 或分层分析。

P24 提供不过滤的 entropy-shaped advantage，但其正负分支由 reward 符号决定。当前 Brier reward 非负，因此不能把它直接用于 scoring 组。若另立实现臂，必须先用 outcome 定义方向，再说明混合 correctness 的同奖励组如何处理。该扩展没有 P24 的原文实验支持，状态仍为 `hypothesis`。

### I05. 异步诊断先于新纠正算法

P21 的 leak 需要同一 prefix 上 trainer 和 engine 的分布。仅有 sampled-token 或 engine top-k logprob 不足以重算它。当前最小交付应是记录合同，而不是 GRACE 实现。

每条轨迹保存 rollout weight step、trainer old weight step、refresh step、engine 与量化配置、两类 logprob、ratio 和 mask。然后分别画出刷新前后、不同 lag 和不同 token confidence 下的失配。只有这些证据支持时，才选择 refresh、TIS 或其他 correction。

### I06. 把奖励作弊检查加入双峰 pilot

P01 表明奖励形式会改变低正确率区域的激励，且效果随数据集和难度变化。ADR-0007 已定义双峰低置信危害区。两者都要求在 pilot 中查看低置信答案，而不是只看平均 reward。

按题目参考正确率和 confidence 分桶报告 accuracy、outcome、abstain/Unknown、格式失败和 reward。将“做错且低置信得高奖励”与“模型实际故意答错”分开。前者可由奖励公式直接观察，后者需要行为证据，不能仅凭低 accuracy 推断。

### I07. 多次打分的收益必须扣除相关性和成本

对同一 solve segment 重复 rubric 打分。保存每个 confidence、prompt hash、采样参数和生成成本。报告打分组内相关系数、均值与单次读出的 AUROC/Brier 差值。

若所有打分都复制同一偏见，增加次数不会提供独立验证。若聚合提高 AUROC，但高一致错误增加，应保留该负结果。不能用 `1/K` 方差公式代替实测。

### I08. 保留主口径，同时报告指标敏感性

现有 10-bin ECE 用于 RLCR 对齐，不能修改后覆盖历史结果。新增报告可以包含 5/10/20 bins、近似等量分箱、bin counts 和 SmoothECE。主判据仍由预注册决定。

若不同合理口径改变 A/B 排序，说明当前证据不足以支持稳定校准优势。此时应检查置信度离散化、样本量和 outcome 协议，而不是选择最有利的口径。

### I09. 单独验证 advantage 解耦

P23 在同一响应内分别计算 reasoning 和 confidence advantage。它的 Table 3 消融支持继续研究解耦，但没有测试 Cygnus 的独立训练行和 Brier reward。

最小设计保留 ADR-0008 的两类训练行、采样、mask、ratio、clipping 和损失权重。分离臂沿用 `Norm_group(R_solve)` 与 `Norm_group(R_scoring)`。共享臂对每个配对计算 `Norm_group(R_solve+λR_scoring)`，再将同一个 advantage 用于对应两行。配对规则和无效 scoring 行的处理必须预注册。

主要判据是 held-out AUROC 提升且 Brier 不恶化。常规解题 accuracy 继续作为保护指标。逐段报告非零 advantage 比例、梯度范数和有效 token。若两臂差异同时伴随 mask、数据或损失变化，就不能将结果归因于 advantage 解耦。

## 不建议直接采用的做法

| 做法 | 原因 |
| --- | --- |
| 用纯 Brier reward 替换 RLCR | P01 中纯 Brier 不含独立正确性项，出现接近零准确率；目标不同 |
| 用 GSPO 解决 scoring 组标准差问题 | P19 保留 GRPO 组标准差，改变的是序列 ratio 和 clipping |
| 用 Dynamic Sampling 删除所有零优势段 | 会混合格式失败、同置信度和全对/全错，破坏 ADR-0008 审计 |
| 将 RL-ZVP 的 reward 正分支直接用于 Brier scoring 组 | P24 的正负分支不看 outcome，非负 Brier reward 会统一进入正分支 |
| 将 DCPO 的同响应 `<conf>` 加入常规解题路径 | P23 的协议不同于 ADR-0005，只能借鉴其 advantage 分解 |
| 用 C²GSPG 的序列几何平均概率替换 rubric confidence | 两者语义不同，P03 不能直接支持 ADR-0005 |
| 用 SmoothECE 或 ACE 重算历史最好结果 | 会改变估计目标，不能追溯覆盖固定判据 |
| 用多轮自评名称暗示独立 judge | P04、P05 和 P12 的自评仍由同一模型在相关上下文中完成 |
| 用低置信自动触发答案修订 | P14 显示无外部反馈的修订可能把正确答案改错 |
| 直接部署 GRACE 或 CIS | 需要额外 logprob 合同、数值审计和独立训练实验，本任务未实现 |

## 与现有文档的关系

- ADR-0002 保持 RLCR paper-code 默认奖励。P01 不改变它。
- ADR-0005 保持按需置信度和常规答案协议。I01、I02 和 I09 不改变两条请求路径的分离。
- ADR-0007 的双峰目标是判定型置信度。Brier/ECE 仍是报告量，不能因 P01 的 properness 研究改写该目标。
- ADR-0008 的独立打分组与双段损失是实现前提。P09、P10、P22 和 P23 是相近方法，不是它的验证证据。
- `docs/research/spec-125-final-report.md` 的项目证明优先于外部论文的泛化描述。两者范围不同，不互相替代。
- `docs/research/t10-health-diagnosis-20261211.md` 的 AUROC、ties 和逐样本证据要求继续适用于所有新臂。

## 执行前检查

任何候选进入训练前，先建立对应 issue，并写清基线、单一变量、数据划分、采样预算、主指标、保护指标、中止线和 seed。涉及新策略目标或数学主张时，再登记 Lean claim。最后通过真实 verl 路径检查 mask、old logprob、advantage 和奖励，不以框架无关单元测试替代运行时证据。

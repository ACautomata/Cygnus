---
title: Calibration 场景下相较 Brier 更优的代理奖励
type: research
description: 在 Cygnus 的二值 outcome + 语言化置信度奖励场景下，比较 arXiv 候选代理奖励，选定正确性锚定 Brier 族（对称 MSCR），给出 Lean 4 保证与边界，并把它对应到现有 brier_extra 权重方向。
tags: [calibration, brier, proper-scoring-rule, mscr, surrogate-reward, lean4]
---

# Calibration 场景下相较 Brier 更优的代理奖励

## 结论

有。选定 **正确性锚定的 Brier 族**（correctness-anchored / margin-separated Brier）
`R_{λ,k}(c,q) = λ c − k (c − q)^2`，取 `λ > k > 0`；归一化形式就是
[arXiv:2601.07264](https://arxiv.org/abs/2601.07264) 的**对称 MSCR**
（β₁ = β₂ = β > 0），主配置 β = 1/2：

```
R_MSCR(c, q) = c · [1 + β (1 − (1 − q)^2)] − (1 − c) · β q^2
             = (1 + β) c − β (c − q)^2
             = c + β · [c − (c − q)^2]        （β = 1/2 时等于 c + 0.5 · Eq.8）
```

它相对 Brier / RLCR Eq. 8（`R = c − (c − q)^2`，在 `R_{λ,k}` 中即 λ = k = 1）的严格改进是：

1. **校准**：只要 `k > 0`，期望奖励在 `q = p` 唯一最大（严格 proper），对所有 `p ∈ [0,1]` 成立；
2. **正确性间距**：当 `λ > k` 时，`R(1,q₁) ≥ λ − k > 0 ≥ R(0,q₂)` 对任意置信度成立，
   即任何答对都严格高于任何答错；归一化 MSCR（λ = 1 + β, k = β）的间距恒为 **1**，
   与 β 无关。Brier-1 / Eq. 8 的间距为 **0**：`R(1,0) = R(0,0) = 0`（CS10）；
3. **全区间准确率激励**：当 `λ > k` 时，诚实期望值 `W(p) = (λ − k) p + k p²` 在 `[0,1]` 上
   严格递增，且任意子区间的平均斜率至少为 `λ − k > 0`（CS7）。Brier-1 的 `W(p) = p²`
   在 `p → 0` 处斜率为 0；MSCR 补上了这个低正确率端的零梯度。

在 Cygnus 现有论文代码奖励族里，这等价于**把额外 Brier 权重取负**。现有
`BrierReward` 的公式是 `1 + c/2 − (1 + w)(c − q)² / 2`（`cygnus/audit/reward_comparison.py`），
其中 w = 0 是论文奖励。它等于 `1 + anchoredReward (1/2) ((1 + w)/2)`，正确性间距为
`−w/2`：w > 0 有负间距（T3 已证明的低正确率反转方向），w = 0 间距为零，**w < 0 才有正间距**
（CS13）。推荐候选 `w = −2/3`（即 `brier_coefficient = 1/6`）对应
`R = 1 + 0.5c − (1/6)(c − q)² = 1 + 0.5 · [c − (1/3)(c − q)²]`，与 β = 1/2 的对称 MSCR
只差正仿射变换（`R = 1 + MSCR(β=1/2)/3`），也与 [arXiv:2601.07264](https://arxiv.org/abs/2601.07264)
Table 2 的 weighted Brier λ = 1/3 臂一致。

**“保证准确度也能升高”的边界**：上述保证是**逐结果、逐信念的激励形状**（答对严格优于答错，
且真实正确率 p 越高校准期望奖励越高），不是**跨任意联合策略族的准确率排序保证**。
对任意 `0 < k ≤ λ`，本模块构造了两点策略 A（正确率 `a = 1/2 − k/(8λ) < 1/2`）期望奖励
`a λ`，严格高于常值策略 B（正确率 `1/2`）的 `(λ − k)/2 + k/4`（CS12）。这来自
`W(p) = (λ − k)p + kp²` 中 `k p²` 的凸性（Jensen gap），与 T2 的
`E[p_F²] = Var(p_F) + E[C]²` 是同一机制。因此本候选**不能**承诺“换奖励后训练准确率必然
升高”；训练动力学与最终准确率需要单独对照实验（见下文实验建议）。
[arXiv:2601.07264](https://arxiv.org/abs/2601.07264) 与 [arXiv:2607.04332v2](https://arxiv.org/abs/2607.04332v2)
提供的训练证据支持“相对 Brier 加权过大的臂，MSCR 保持准确率并改善校准”，但仍是经验结论。

本次只新增 Lean 证明与研究文档；**不修改** ADR-0002、ADR-0007、生产奖励配置
或默认系数，也没有运行新的训练实验。

## Calibration 场景定义

本仓库没有名为 “Calibration” 的独立目录或 issue；“Calibration 场景”按 Cygnus 置信度校准
奖励场景理解，即：

- 数据单元：一条解题结果带二值 outcome `c ∈ {0, 1}` 与语言化置信度 `q ∈ [0, 1]`；
- 奖励：格式有效时为论文代码形状 `0.5 + 0.5 c + brier_coefficient · (1 − (c − q)²)`，
  默认 `brier_coefficient = 0.5`（`cygnus/reward/formula.py`、`cygnus/reward/shape.py`），
  格式无效时奖励为 0。条件在格式有效上，它等于 `1 + 0.5 · [c − (c − q)²]`，
  即 RLCR Eq. 8 的仿射变换（`docs/adr/` 与 `docs/wiki/rlcr/reward-and-theory.md`）；
- 评价：accuracy、Brier、ECE、AUROC（`cygnus/reward/calibration.py`、T10 健康诊断）；
- 既有约束：ADR-0002 固定论文奖励形状；ADR-0007 固定双峰门控形状；#125 的 T3 只检验了
  增大额外 Brier 权重（w > 0），其最终建议是保留论文奖励并改估计器；#128 未检验 w < 0。

所有 Lean 定理都在 `proofs/Frontier/Audit/CalibrationSurrogate.lean`（namespace `Frontier`），
使用 `ℚ` 上的静态期望奖励分析，`Layer: L2`。本模块**不是**生产评分实现，也没有
requirement-to-runtime trace 含义：生产入口没有调用这些定义，因此不添加 `@check` 绑定，
也不改变 reward-identity 的 83 条绑定与 55 条承诺命题；它是随 Frontier 全量构建编译的
独立研究审计模块（`proofs/README.md` 记为第 14 个叶子模块）。

## 一手来源

- [Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty](https://arxiv.org/abs/2507.16806v2)（RLCR）：Eq. 8 `R_RLCR(c,q) = c − (q − c)²`；Theorem 1 的 properness 与正确性激励条件；本仓库解读见 `docs/wiki/rlcr/reward-and-theory.md`、`docs/wiki/research/rlcr-accuracy-theorem-boundary.md`。
- [The Confidence Dichotomy: Analyzing and Mitigating Miscalibration in Tool-Use Agents](https://arxiv.org/abs/2601.07264)（2026-01-12，ACL 2026）：提出 margin-separated confidence reward（MSCR）；Table 2 在 Qwen2.5-3B/7B 与 Qwen3-4B、NQ/HotpotQA/SimpleQA-verified 上比较 weighted Brier 与 MSCR；附录给出加权 Brier 间距 `1 − λ`、MSCR 间距 1（与 β 无关）的引理。本模块把其奖励公式形式化为 CS4–CS11。
- [On the effectiveness of reward functions in reinforcement learning for confidence calibration of large language models](https://arxiv.org/abs/2607.04332v2)（Tan 等，2026-10-06）：Definition 2/3 的 non-hackable 条件、Theorem 1 的充要刻画、Brier-k 仅 k ≤ 1 不 hackable、Brier-1 严格 non-hackable、Table 2 的准确率对照；本仓库既有条目见 `docs/wiki/related/reward-and-calibration.md` 的 P01，低正确率倒排的 Lean 结果见 #125/T3。
- [Betting on Truth: Shaping LLM Metacognitive Confidence through Game-Theoretic Incentives and Batch Contrast](https://arxiv.org/abs/2612.23649)：`S_β = Y − β(p − Y)²`，β = 1 即 Eq. 8，β < 1 给出 `p = 0` 处正斜率；但论文用的是 prompting/elicitation 协议而非 RL 训练。
- [Mitigating LLM Hallucination via Behaviorally Calibrated Reinforcement Learning](https://arxiv.org/abs/2512.19920v3)：风险加权奖励族 `R_u = 2y ∫₀^p u + 2 ∫_p^1 t u − 1`，均匀权重还原 Brier，截断 Beta 权重给出更强的过度自信惩罚；AIME 上 Accuracy–Brier 为 0.755（Brier）对 0.701（CE 风格），准确率下降，故不作为本项目推荐。
- [Calibration-Aware Policy Optimization for Reasoning LLMs](https://arxiv.org/abs/2604.12632)：logistic AUC 代理损失，给出 AUC-consistency 与 regret 界，保证对象是排序指标 AUC 而非 accuracy，也未给出逐结果正确性间距；属于 surrogate loss 而非奖励形状候选。
- 其他检索到但不作为推荐的候选：CSR 语义校准奖励（[Calibrating LLMs with Semantic-level Reward](https://arxiv.org/abs/2605.15588)，单独使用存在低准确率不动点，需配合 RLVR 与课程）、PSPO（[Beyond Sharpening: Proper Scoring Policy Optimization for Online LLM Reasoning](https://arxiv.org/abs/2611.37158)，pass@1 = ½ Brier + ½ 锐化项，无正确性间距保证）、proper scoring rule 形式对照（[Can an Agent Learn to Predict Its Own Failure? Outcome-Grounded Confidence Calibration in LLM Agents](https://arxiv.org/abs/2610.18614) 报告多种 proper 奖励的 AUROC 接近、估计器影响更大；[How Proper Scoring Rules Shape LLM Forecasting](https://arxiv.org/abs/2608.28482) 报告 Brier 最优于 Brier/AUC、log 最优于 log/ECE）。
- 本仓库既有结论：`docs/wiki/research/ticket-2-joint-policy.md`（T2 联合策略倒排）、`docs/wiki/research/spec-125-final-report.md`（#125 T3 只覆盖 w > 0）、`proofs/Frontier/Audit/RewardComparison.lean`（`brierExtraHonest` 与低正确率反转）。

## 候选比较与选择理由

| 候选 | 公式（按 `c ∈ {0,1}`） | 严格 proper | 正确性间距 | 相对 Brier 的取舍 |
| --- | --- | --- | --- | --- |
| RLCR Eq. 8 / Brier-1 | `c − (c − q)²` | 是 | **0**（`q=0` 处答对=答错） | 基线；`W(p)=p²` 在 `p→0` 斜率 0 |
| 加权 Brier `c − λ_B(c−q)²`，λ_B > 1 | 是 | 负 | T3 证明有低正确率局部极大（反转） |
| 加权 Brier，λ_B = 1/3（对称 MSCR β=1/2 的缩放） | 是 | `2/3`（缩放后归一为 1） | [arXiv:2601.07264](https://arxiv.org/abs/2601.07264) Table 2 中 weighted Brier λ=1/3 与 MSCR 同量级，MSCR 多数设置更好 |
| **对称 MSCR β₁=β₂=β** | `(1+β)c − β(c−q)²` | 是 | **1（归一化）**，与 β 无关 | 推荐；β=1/2 时 `w = −2/3` |
| 非对称 MSCR β₁≠β₂ | `c·[1+β₁(1−(1−q)²)] − (1−c)β₂q²` | 否（β₁≠β₂ 时最优报告偏离 `p`） | 有 | 本模块只形式化对称情形；若用非对称形式，需另立主张并检验校准 |
| 纯 log loss / 纯 Brier | — | 是（对数） | 无独立正确性锚点 | [arXiv:2607.04332v2](https://arxiv.org/abs/2607.04332v2) Table 2 中准确率接近零；[arXiv:2608.28482](https://arxiv.org/abs/2608.28482) 中对数分数 ECE 更好但无 accuracy 保证 |
| CE 风格风险加权（[arXiv:2512.19920](https://arxiv.org/abs/2512.19920v3)） | 权重截断 Beta | 是 | 有（由累积权重视） | 过度自信惩罚更强，但论文实验准确率低于 Brier |
| CAPO 的 AUC 代理损失（[arXiv:2604.12632](https://arxiv.org/abs/2604.12632)） | logistic surrogate | 保证对象为 AUC | — | 不是准确率正确性间距；且是 loss 不是奖励形状 |

选择对称 MSCR / 正确性锚定族的原因：它是检索到的候选中唯一同时满足 (a) 严格 proper、
(b) 任意 `q` 下正确结果严格高于错误结果且间距不随 β 衰减、(c) 诚实期望值全区间严格递增、
(d) 已有 LLM RL 训练证据显示相对 λ=1 的加权 Brier 保持准确率且相对 λ=1/3 多数设置不差、
(e) 能精确映射到 Cygnus 已存在的 `brier_extra` 权重参数（w < 0 方向）的奖励族。

## 主张—定理记录

以下定理全部在 `proofs/Frontier/Audit/CalibrationSurrogate.lean`，namespace `Frontier`。
定义：`anchoredReward lam k c q = lam * c − k * (c − q)^2`，
`anchoredExpected lam k p q = p * anchoredReward lam k 1 q + (1 − p) * anchoredReward lam k 0 q`，
`anchoredHonest lam k p = anchoredExpected lam k p p`，
`mscrReward b1 b2 c q = c * (1 + b1 * (1 − (1 − q)^2)) − (1 − c) * (b2 * q^2)`。
实现对应：`cygnus/audit/reward_comparison.py::BrierReward.reward` 在 w = 0 时是
`1 + anchoredReward (1/2) (1/2)`，额外权重 w 对应 `anchoredReward (1/2) ((1+w)/2)`；
`cygnus/reward/formula.py::RewardFormula.compose` 的 `brier_coefficient` 对应同一参数族。
Lean 只分析期望奖励，不执行生产代码，也不覆盖采样与训练动力学。

| claim_id | 精确陈述与范围 | Lean 对应物 | 前提与边界 | 状态 |
|---|---|---|---|---|
| CS1 | 期望奖励分解为 `(λ−k)p + kp² − k(p−q)²` | `anchored_expected_decomp` | 固定 Bernoulli(p) 与任意 q；纯代数恒等式 | proved |
| CS2 | 诚实报告 `q=p` 时期望为 `(λ−k)p + kp²` | `anchored_honest_value` | 同上 | proved |
| CS3 | 诚实与任意报告的期望差为 `k(p−q)²` | `anchored_expected_sub_self` | 同上 | proved |
| CS4 | `k>0` 时 `q=p` 对每个 `p∈[0,1]` 唯一最大化期望奖励 | `anchored_calibration_unique_maximum` | 静态单候选；不含有限训练 | proved |
| CS5 | 任意 `q∈[0,1]`，`R(1,q) ≥ λ−k` | `anchored_correct_lower_bound` | `k≥0` | proved |
| CS6 | 任意 `q`，`R(0,q) ≤ 0` | `anchored_wrong_upper_bound` | `k≥0` | proved |
| CS7 | `0<k<λ` 时 `W(p)` 在 `[0,1]` 严格递增，区间斜率至少 `λ−k>0`，并给出精确差式 | `anchored_strict_correctness_incentive` | 固定信息状态；不是训练准确性保证 | proved |
| CS8 | `0<k<λ` 时任意 `R(1,q₁) ≥ R(0,q₂) + (λ−k)` 且严格大于 | `anchored_strict_reward_margin` | 归一化 MSCR 的间距为 1 | proved |
| CS9 | `k>λ>0` 时诚实期望值在内部点 `p*=(k−λ)/(2k)` 低于 `p=0` 的值，值 `−(k−λ)²/(4k)` | `anchored_extra_brier_low_rate_reversal` | 解释 T3 w>0 方向的静态反转；不涉及训练 | proved |
| CS10 | Brier-1（λ=k=1）有 `R(1,0)=R(0,0)=0`，`W(0)=0`、`W(1/2)=1/4` | `brier_one_margin_tie_witness` | Eq. 8 的零间距与 `W(p)=p²` 见证 | proved |
| CS11 | 对称 MSCR（β₁=β₂=β）在 `c∈{0,1}` 上等于 `anchoredReward (1+β) β` | `mscr_symmetric_eq_anchored` | 仅对称 β₁=β₂；非对称不在此结论内 | proved |
| CS12 | 对任意 `0<k≤λ`，存在准确率 `a=1/2−k/(8λ)<1/2` 的策略 A，其诚实期望奖励 `aλ` 严格高于准确率 `1/2` 的策略 B 的 `(λ−k)/2+k/4` | `anchored_joint_policy_accuracy_inversion_witness` | 反驳“该族保证任意联合策略族准确率排序”；训练动力学另计 | refuted（跨策略无条件版本） |
| CS13 | Cygnus 论文代码参数化 `1 + anchoredReward (1/2) ((1+w)/2)` 在 `q=0` 的正确性间距为 `−w/2`，正间距当且仅当 `w<0` | `paper_code_extra_brier_margin` | 只映射奖励数值；不改变生产配置 | proved |

CS9 与既有 `audit_brier_extra_weight_static_low_rate_reversal`（T3，`proofs/Frontier/Audit/RewardComparison.lean`）
的关系：T3 用 `brierExtraHonest w p = 1 + (p − (1+w)p(1−p))/2` 覆盖 `w > 0`；本模块的
`anchoredExtraBrierLowRateReversal` 等价覆盖 `k > λ`（即 Cygnus 的 `w > 0`），并同时给出
`0<k<λ`（`w<0`）的超额正间距。两者不冲突，合起来说明“Brier 权重方向决定正确性激励符号”。

## 为什么“准确度也能升高”只能在两种意义上表述

**可证明的意义（逐结果与逐信念）**：CS8 说明对同一信息状态、任意两个报告置信度，答对分支
永远严格高于答错分支，间距不因模型把置信度报得很低而消失；CS7 说明真实正确率 p 增加时，
校准后的期望奖励严格增加且斜率有正下界。与 Eq. 8 相比，这消除了 `q=0` 处“最有把握的答错”
与“最诚实的答对”同奖励的激励重叠，以及 `p→0` 时正确性压力趋零的问题。这正是
[arXiv:2607.04332v2](https://arxiv.org/abs/2607.04332v2) 所称 strict non-hackable 与
[arXiv:2601.07264](https://arxiv.org/abs/2601.07264) 的 margin separation 含义。

**不可证明的意义（任意联合策略族的排序与训练后准确率）**：CS12 说明即使对 `λ>k` 的严格
间距族，跨策略比较仍被 `k p²` 的凸性支配：一个低准确率但高确定性（p 两极分化）的策略可以
比中等准确率策略获得更高期望奖励。T2（`docs/wiki/research/ticket-2-joint-policy.md`）已在联合报告
状态下给出同一机制；因此任何“正确性线性项 + 严格 proper 评分项”的联合目标都存在此边界，
不是 MSCR 特有的缺陷，也不是换一个 proper 评分规则能消除的。`λ−k` 越大，低准确率反转的
相对幅度越小（CS12 中差值固定为 `k/8`，而 λ 与整体尺度同比例增大），但不会为零。

**训练证据（empirical，不是保证）**：[arXiv:2601.07264](https://arxiv.org/abs/2601.07264)
Table 2 中，weighted Brier λ=1（对应 Brier 权重过大的方向）在 Qwen2.5-3B NQ 上准确率
22.3、baseline 43.1、ECE 0.091；λ=1/3 恢复到 44.5、ECE 0.307；MSCR（β₁=β₂=0.5）
为 45.5、ECE 0.303、Brier 0.303、AUROC 0.699。该论文在多个模型/数据集上报告 MSCR 的准确率
与 ECE 权衡好于 λ=1 与 λ=1/3 臂，但不能外推为“任何 base/数据/预算下 MSCR 必然提高准确率”。
[arXiv:2610.18614](https://arxiv.org/abs/2610.18614) 也提示 proper 奖励形式之间的差异
常小于估计器（RLOO 与 GRPO）差异。因此本项目的候选只能作为预注册实验臂，不能写成已证明的
训练增益。

## 对 Cygnus 的映射与建议实验臂

现有论文代码奖励（格式有效时）为 `R_paper(c,q) = 1 + c/2 − (c − q)²/2 = 1 + 0.5·Eq.8`。
若引入 `brier_extra` 权重 w（`BrierReward.reward = 1 + c/2 − (1+w)(c−q)²/2`），则：

- `w = 0`：论文奖励，间距 0（CS10）；
- `w > 0`：间距 `−w/2 < 0`，T3 已证明低正确率局部反转（CS9），#125 已否决；
- `w < 0`：间距 `−w/2 > 0`，恰为本文推荐的锚定族；
- `w = −2/3`：`R = 1 + 0.5c − (1/6)(c−q)² = 1 + 0.5·[c − (1/3)(c−q)²]`，与 β=1/2 的对称
  MSCR 只差 `R = 1 + R_MSCR/3`，即 `weighted Brier λ=1/3` 的现有实现形式。

因此最小改动实验是单因素臂：保持格式项、outcome 项、base 模型、训练与评测 prompt、数据、
生成预算不变，只把 `brier_coefficient` 从 0.5 降到 1/6（或新增一个允许负 `brier_extra` 权重
的内部审计臂），与 paper 奖励臂（w=0）及可选 weighted Brier λ=1 退化对照臂比较。预注册
判据建议至少包括：

- 主判据：同预算 held-out accuracy（多随机种子均值与逐题配对差值）不显著低于 paper 臂，
  同时 Brier/ECE 不恶化；AUROC 作为区分度指标独立报告；
- 机制检查：按参考正确率与 confidence 分桶报告低置信错误率、正确/错误结果奖励间距、
  实际 `brier_term` 与 confidence 分布，确认奖励变化确实改变了激励形状而非只改变常数偏移；
- 保护线：准确率相对 paper 臂下降超过预注册阈值，或低置信错误奖励上升，即中止并保留负结果；
- 协议要求：按 `AGENTS.md` 从干净的 `release/<x.y.z>` 分支提交，开 issue 记录公式、运行 ID、
  证据与验收结论；本次未创建 issue 或运行实验。

**不建议**在同一臂中采用非对称 MSCR（β₁ ≠ β₂）：其最优报告一般不等于 `p`，会破坏
properness 前提；本模块也未对它建立任何定理。也不建议把本候选写成 ADR-0002/0007 的新默认，
在实验证据齐全前只作为独立审计/实验候选。

## 验证与未完成范围

已执行（本次工作树，基于 `develop` 的 `feature/calibration-surrogate-reward`）：

- `uv run python proofs/tools/prepare_proofs.py --clean --json`：干净重建 Frontier 成功
  （`success=true`、`reused_build=false`，含 `Frontier.Audit.CalibrationSurrogate`，生成
  15 个 `.olean`：14 个叶子模块 + 汇总模块）；
- 临时 `#print axioms` 探针：13 条新定理全部只依赖
  `[propext, Classical.choice, Quot.sound]`，无 `sorryAx` 或自定义公理；
- `uv run pytest -q tests/test_proof_sources.py`：1 passed；
- `uv run python .github/scripts/validate.py --scope full --check proof`：[PASSED] proof；
- `uv run python .github/scripts/validate.py --scope ticket`：`shell-syntax` passed，
  `python-tests` skipped（相对 HEAD 无定向测试映射）；
- 源码禁止项扫描：`sorry|admit|native_decide|axiom` 无命中；
- 未向 `tests/` 新增 Lean 证明测试（按用户指示“Lean 证明不要进 tests/，能编译就是对的”）；
- `reward-identity` 检查未在本地完整运行（绑定的 83 条 `@check` 关系未改动；该检查由 PR CI
  按仓库工作流执行）。

未完成或边界：

- 未运行任何新训练实验，经验准确率收益保持 `empirical`；
- 未修改生产奖励公式、ADR、默认系数或 `brier()` 的非负权重限制；
- 未形式化非对称 MSCR 的 Bayes act、风险加权 CE 族与其他候选论文；
- 未做独立 kernel 重放（仅 `lake build` 与 `#print axioms`）；
- 未更新 TeX 文稿（本次为研究文档 + Lean 证明，不宣称实验结论）。

## 需要用户决定的事项

1. 是否为 `w = −2/3`（等价于对称 MSCR β=1/2 / weighted Brier λ=1/3）建立实验 issue 与
   `release/<x.y.z>` 实验，与 paper 臂做多随机种子单因素对照？
2. 在运行实验前，是否允许在内部审计/实验配置中放开负 `brier_extra` 权重（当前
   `cygnus/audit/reward_comparison.py::brier()` 拒绝负权重），还是只把公式写进实验配置而不改
   现有 audit 入口？
3. 是否把本页的候选同步写入 `docs/wiki/related/` 的 P31/I12 之外的改进索引条目，或在 issue
   中展开预注册数值？

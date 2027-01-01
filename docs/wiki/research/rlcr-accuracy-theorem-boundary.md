---
title: RLCR 准确率与 Theorem 1 的边界
type: research
description: 用原始论文与 Lean 4 区分静态共同最优和有限训练后的准确率比较，并记录实验现象的解释边界。
tags: [rlcr, rlvr, accuracy, theorem, lean4]
---

# RLCR 准确率与 Theorem 1 的边界

## 结论

论文 Theorem 1 不推出 RLCR 训练后的准确率应当高于 RLVR。对固定候选族，在置信度已经校准且总体最优可达时，二者的最优候选集合相同，最优期望准确率也相同。实验中小幅高低波动不与这个静态结论矛盾；它既不能证明有限 GRPO 训练达到共同最优，也不能证明哪种方法的最终准确率严格占优。

“RLCR 总是更低”也不符合原论文的全部表格：HotPotQA 训练的 OOD 平均为 56.2，高于 RLVR 的 53.9；Qwen3 的 OOD 平均为 65.6，也高于 RLVR 的 65.5。分布内主结果及 OlMo-2 上多次略低是观察，不是被多随机种子方差分析证实的系统规律。

## 一手来源

- 论文：*Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty*，arXiv:2507.16806v2，`iclr2026_conference.tex` SHA-256 `816662875d30d2157998d10cb647f4deae5ec1a89eac2934a82ca5cecde3ff15`。
- Theorem 1：tex L387–413；附录证明 L1215–1584；主结果 Table 1 L738–815；训练协议 L1606–1624；analysis 消融 L1011–1082；OlMo-2/Qwen3 L1963–2048。
- 表格的程序化副本：`docs/wiki/rlcr/data/paper-tables.json`；奖励、协议和分数据集解释见 `docs/wiki/rlcr/reward-and-theory.md`、`docs/wiki/rlcr/experiments-hotpotqa.md`、`docs/wiki/rlcr/experiments-math.md`、`docs/wiki/rlcr/ablations-and-baselines.md`。
- 新 Lean 模块：`proofs/Frontier/Audit/PaperAccuracy.lean`；公理探针：`tests/audit/test_frontier_paper_accuracy.py`。
- 不同信息状态下的既有联合策略边界：`docs/wiki/research/ticket-2-joint-policy.md` 与 `proofs/Frontier/Audit/JointPolicy.lean`。

> **Superseded（2027-01-01，#276 / #283）**：`proofs/Frontier/Audit/PaperAccuracy.lean`、
> `tests/audit/test_frontier_paper_accuracy.py` 与 `proofs/Frontier/Audit/JointPolicy.lean` 已随未绑定定理删除；
> 下表 PA1–PA6 的 `paper_*` Lean 声明不再属于形式化承诺范围，其边界改由 Python 测试与文档声明。
> PA7–PA8 仍为 empirical / 未证明。原始记录保留不改写。

## 主张—定理记录

以下都使用论文 Eq. 8 `R(c,q)=c-(q-c)^2`，而不是 Cygnus 的格式加权仿射实现。`PaperCandidate` 显式要求 Bernoulli 正确率 `p` 与报告置信度 `q` 都在 `[0,1]`；`PaperCalibrated` 显式表示 `q=p`。所有定理位于 `Frontier` namespace。

| claim_id | 精确陈述与范围 | Lean 对应物 | 前提与边界 | 状态 |
|---|---|---|---|---|
| PA1 | 固定 `p,q`，Eq. 8 期望奖励为 `p²-(p-q)²` | `paper_expected_rlcr_eq` | 只对 Bernoulli 指示变量取期望；不是序列级风险 | proved |
| PA2 | 固定候选 `p`，`q=p` 唯一最大化期望奖励 | `paper_calibration_unique_maximum` | `p,q∈[0,1]`；无训练动力学 | proved |
| PA3 | 校准时 Eq. 8 期望奖励为 `p²`，RLVR 期望奖励为 `p` | `paper_calibrated_rlcr_eq_sq` | 同一固定 Bernoulli 候选 | proved |
| PA4 | 固定有限候选族中，校准 RLCR 与 RLVR 的最大化候选完全相同 | `paper_rlcr_opt_iff_rlvr_opt` | 候选族逐项 `q=p`；比较总体期望而非采样估计 | proved |
| PA5 | 上述共同最优者的准确率相同，不是 RLCR 严格更高 | `paper_optimal_accuracy_eq` | 与 PA4 相同；不蕴含有限步可达性 | proved |
| PA6 | 放弃逐项校准后，较高 Eq. 8 期望奖励可对应较低正确率 | `paper_uncalibrated_lower_accuracy_witness` | 显式见证 `a=(p=3/5,q=0)`、`b=(p=1/2,q=1/2)`；只反驳无条件排序 | refuted（无条件版本） |
| PA7 | 真实 GRPO 有限样本训练达到静态共同最优 | 无；不在本模块建模 | 需要采样、更新、停止条件与收敛证据 | empirical / 未证明 |
| PA8 | 某个具体训练机制造成论文全部小幅准确率差 | 无 | 原论文没有多随机种子准确率方差与针对性训练消融 | empirical / 未识别 |

PA4 的证明由 `p_i²≥p_j² ↔ p_i≥p_j` 完成，使用 `p_i,p_j≥0`；PA5 由双向最优性直接得到 `p_i=p_j`。PA6 中 `a` 的期望奖励为 `2/5`，`b` 为 `1/4`，但 `b` 的正确率 `1/2` 小于 `a` 的 `3/5`。它不是全局反例：固定候选上总可选择校准置信度，因此 PA1–PA5 与 PA6 可同时成立；PA6 只说明训练过程中未校准状态不在正确性排序结论内。

## 原论文证明的两个排版问题

附录 L1432 附近把 `W(p)=λp-[pS(p,1)+(1-p)S(p,0)]` 写成了 `λp-pS(p,1)+(1-p)S(p,0)`，漏了第二个括号；L1468 附近把导数收尾写成 `S(p,1)-S(p,0)`，漏了 `λ`。前一行 `λ-S(p,1)+S(p,0)` 才是正确形式。对 Brier 特例可直接计算 `W(p)=p²`，所以这些排版问题不推翻本文的 PA1–PA5，也不是实验准确率略低的原因。

## 实验现象与解释强度

| 训练/评测汇总 | RLVR Acc | RLCR Acc | RLCR−RLVR（百分点） |
|---|---:|---:|---:|
| Qwen2.5 HotPotQA / HotPotQA | 63.0 | 62.1 | −0.9 |
| Qwen2.5 HotPotQA / 6 个 OOD 平均 | 53.9 | 56.2 | +2.3 |
| Qwen2.5 Big-Math / Math 三集平均 | 72.9 | 72.7 | −0.2 |
| Qwen2.5 Big-Math / 5 个 OOD 平均 | 52.5 | 50.9 | −1.6 |
| OlMo-2 HotPotQA / HotPotQA | 61.7 | 61.3 | −0.4 |
| OlMo-2 HotPotQA / OOD 平均 | 50.8 | 49.3 | −1.5 |
| Qwen3 HotPotQA / HotPotQA | 62.7 | 61.8 | −0.9 |
| Qwen3 HotPotQA / OOD 平均 | 65.5 | 65.6 | +0.1 |

HotPotQA 验证集有 1000 题，−0.9 个百分点相当于 9 题；Math 的三集平均只有 −0.2 个百分点。评测为 temperature 0，减少同 checkpoint 的采样波动，但不消除训练随机种子、数据顺序、rollout 和有限验证集差异。论文未报告多随机种子的准确率均值/误差条，因此不能把上述差值解释为显著、稳定的准确率排序。

可能原因按证据强弱排列：

1. **理论结论被读强了（已由 Lean 确定）**：`p²` 与 `p` 给出相同最优，而非不同最优准确率。原文 L709 也只声称 `comparable`，不是更高。
2. **静态最优不等于训练可达（定理范围外）**：实验使用 1 epoch、32 responses/prompt、无 KL；共享参数、有限样本、BNPO/GRPO、停止点和 OOD 分布均不在 Theorem 1 内。小差距可以只是不同优化轨迹，当前材料无法进一步归因。
3. **联合校准前提与整条策略准确率不是同一对象（已有 T2 边界）**：论文固定 `y` 使用 `p_y`；若在报告信息状态 `F` 上令 `p_F=P(C=1|F)`，联合最优报告的二阶矩是 `E[p_F²]=Var(p_F)+E[C]²`，不是一般的 `E[C]`。确定性 verifier 且完整报告状态决定 `C` 时才化为准确率。因此不能把固定候选排序直接外推成任意联合策略的准确率支配。
4. **实际训练同时改变输出协议（有实验提示，未隔离因果）**：RLCR 生成 `think/answer/analysis/confidence`，RLVR 训练只生成 `think/answer`，prompt 不同。HotPotQA analysis 消融中 token 数为 249 vs 92，准确率 62.1 vs 63.0；去掉 analysis 后 RLCR 仍为 61.7。这些不是重新训练的无 analysis 对照，不能估计 reward 本身的准确率效应。
5. **SFT+RLCR 的额外退化是另一处理臂**：Math OOD 43.8 的降幅不能归因于 Brier 项。原文修改 prompt 后恢复到 49.8，显示格式/协议效应；该变体还含 500 例 SFT warmup，不应与普通 RLCR 混为一谈。

因此最稳妥的回答是：**理论与小幅准确率差没有矛盾，因为理论没有承诺严格准确率优势；具体差值的因果来源尚未被原实验识别。** 不应把“校准项必然降低准确率”“GRPO 方差就是原因”或“证明错误导致实验下降”当成已证实结论。

## 可区分这些解释的实验

- 相同 base、训练/评测 prompt、输出标签和 token 预算，至少多随机种子报告每臂准确率均值、标准差与逐题配对差；分别报告 ID/OOD，不只报告平均。
- 在同一 RLVR checkpoint 上做校准继续训练，与从 base 联合 RLCR 分开；保留纯正确率、Eq. 8、代码仿射实现三组，检查格式项与权重。
- 同时记录 accuracy、`E[(p-q)²]`、平均期望 Eq. 8 与 checkpoint 曲线。PA1 给出 `E[R_RLCR]=E[p²]-E[(p-q)²]`，可检查差异是否发生在校准项、正确率项或训练未收敛。
- 区分固定候选的 `p_y`、报告状态条件率 `p_F` 与边际准确率，禁止在分析脚本中无下标互换。

这些是验证方案，不是本次已运行的新训练实验；Lean 结果也不验证 Python、verl 配置或论文训练轨迹。

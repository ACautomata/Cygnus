---
type: analysis
title: 置信度用于 Test-Time Scaling 与自洽性
description: 论文如何用 verbalized confidence 做 max-confidence 与 confidence-weighted majority vote，以及置信度集成的校准增益与自洽性分析。
tags: [test-time-scaling, self-consistency, confidence, calibration]
---

# 置信度用于 Test-Time Scaling 与自洽性

出处：§4.4 *Can verbalized confidences be used for test-time scaling?*（tex L888–948）、§4.5 *Are verbalized confidences self-consistent?*（tex L949–1009）、图 `fig:inf-scaling-results`（tex L877–885）、`fig:self-consistency`（tex L968–975）。

## 1. 用置信度做 Test-Time Scaling（§4.4）

给定 N 条响应 `y_1..y_N`：

- **max-confidence**：选 verbalized confidence 最高的响应，是 Best-of-N 的置信度版。
- **confidence-weighted majority vote**：用置信度加权投票，是 weighted majority vote 的置信度版。
- 论文强调两者**不需要额外监督或外部 reward model**；前提是模型校准良好，选高置信度响应自然提高准确率。

对比基线（始终可算）：
- **max generation likelihood**：用平均句概率 `R = p(y|x)/|y|` 做 Best-of-N；
- **generation likelihood-weighted majority vote**：用该似然分数加权投票。

**实验设置**：用 Hotpot 训练的 RLCR 模型生成，在表 1 的 7 个数据集上平均准确率（`fig:inf-scaling-results`a，tex L920–927）。
**结果**：准确率随 N 增大而提升；**confidence-weighted majority vote 优于普通 majority vote、max-confidence 与两个 likelihood 基线**。max-confidence 弱于投票类方法，但在不能聚合答案的开环任务（如程序合成）仍有价值（论文注，tex L911–913）。

### 置信度集成（TTS calibration，tex L928–948）

对固定答案 `y`，采样 K 条 analysis CoT `z_1..z_K ~ p(·|x, y)`，各自给出 `q_i`，取平均 `q̄ = (1/K)Σq_i`（`fig:inf-scaling-results`b，7 个数据集平均 Brier）：

- Brier 随集成规模 K 增大而下降，但**绝对增益温和**；论文解释为多数问题「uncertainty about uncertainty」低，平均不会显著改变估计，只在困难问题上减少残余噪声。
- 该操作只适用于 verbalized confidence：classifier/probe 要集成需多模型或多头训练。

## 2. 自洽性（§4.5，tex L949–1009）

### Intra-solution coherence

固定答案 `y`，采样 K 条 analysis CoT，每条给出 `q_i`，看同一答案下置信度的标准差（`fig:self-consistency`a，7 个数据集，Hotpot 训练的 RLCR）。大多数样本标准差低，说明模型对同一答案的置信度稳定（低「uncertainty about uncertainty」）。

### Inter-solution consistency

对答案互斥的任务，设 N 条响应 `{y_i, q_i}`，不同答案集合 `{a_1..a_K}`，每个答案的平均置信度：

```
q̄_k = Σ_i 1{y_i ≡ a_k} · q_i / Σ_i 1{y_i ≡ a_k}
```

一致性期望 `Σ_k q̄_k ≤ 1`（答案集合穷尽时取等号）。`fig:self-consistency`b 的 swarm plot（3 个代表性数据集）：

- **分布内 HotpotQA**：RLCR 的置信度之和紧密聚在 1 附近；
- **OOD**：RLCR 与 RLVR 都过自信（和超过 1），但 RLCR 显著更接近理想值；论文承认 OOD 仍有明显改进空间。

另见附录 *Confidence Distributions* 的 per-input 分析（见 [generalization-and-distributions.md](generalization-and-distributions.md)）。

## 对改进与对比试验的含义

1. TTS 精度增益是用**单个 Hotpot 训练模型**在 7 个数据集上测的；本地复现需同模型同协议，或作为新的对比臂重新测（见 [gaps-and-hypotheses.md](gaps-and-hypotheses.md) H5）。
2. 置信度集成增益小意味着「采样多条 analysis 取平均」不是高收益改进方向；相对更有希望通过改变奖励形状/训练信号提升单条置信度质量。
3. 自洽性之和 `Σq̄_k` 在 OOD > 1 是**可量化的残余过自信指标**，可以作为新方法（如双峰/判定型置信度不适用此指标，注意区分概率型校准）之外的评估量；但需先确认与 Cygnus 的 `置信度双峰` 区别。

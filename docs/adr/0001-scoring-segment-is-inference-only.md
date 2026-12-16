---
status: accepted
---

# 打分段纯推理，不接收梯度

> 范围更新：`rubric-rlcr-st` 并列臂由 ADR-0008 改为训练打分段；本 ADR 继续约束旧 `rubric-rlcr` 臂及其历史复算。

本方法（rubric-rlcr）用论文代码实现的 RLCR 奖励训练解题段：格式、答案正确性、Brier 三项各占 0.5。置信度由 policy 在解题之后通过 rubric 打分给出。打分段只做推理：它的 token 不进 loss，打分结果只作为 reward 的输入。这样做符合 rubric 打分的标准做法。judge 的生成本来就是纯推理，judge 的输出只聚合成一个标量再进入 reward（RaR、RLCF、HealthBench 都是这样）。

## Considered Options

- **打分段进梯度**（两段共用一个 advantage）。这是 RLCR 的做法。它能训练置信度，但要改 loss mask，训练路径不再是标准单轮 GRPO。

## Consequences

- 解题 rollout 走标准单轮路径，我们的代码只在 reward 接口处给一个标量。GRPO / DAPO / GSPO 的切换只是 verl 配置，打分段不参与。
- 置信度不被训练，校准指标没有保证。论文里置信度未经训练的对照（RLVR，事后用 prompt 问）AUROC 是 0.50。所以训练中要记录打分器的 AUROC。
- 打分器与 policy 共享权重，会随训练漂移。
- 解析失败时不能重罚解题段。在论文代码的奖励形式下，Brier 项记 0 是最低分。改用中性填补：取组内有效置信度的均值。
- 「打分段进梯度」保留为后续对照配置。

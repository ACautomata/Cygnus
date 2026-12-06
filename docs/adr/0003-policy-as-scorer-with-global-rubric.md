---
status: accepted
---

# 打分器用 policy 自己，rubric 是固定的全局文本

置信度由被训练的 policy 自己用 rubric 打分给出。rubric 是一份固定的全局文本，所有题目共用：四条通用检查项和两条行为规则。没有离线生成，没有类别和权重。原因：设计意图是让置信度来自 policy 自身的自省，rubric 只约束自省的方向。这样不需要服务器上另有一个强模型来写 rubric，也不存在 rubric 写出最终答案的问题。

## Considered Options

- **独立的 judge 模型**（RaR、RLCF、HealthBench 的做法）。judge 不随训练漂移，但置信度不属于 policy。
- **每题离线生成带权重的 rubric**（RaR、RLCF 的做法）。更贴合题目，但需要强模型。而且 rubric 可能写出最终答案，让打分器退化成验证器。
- **policy 在打分时先写 rubric 再打分**。rubric 质量绑在被训练的 policy 上，每条 rollout 多一次生成。

## Consequences

- 没有找到先例。rubric 打分的三个一手来源里，judge 都是独立模型。
- 打分器与 policy 共享权重，会随训练漂移。主实验要记录打分器的 AUROC。
- 置信度不被训练（见 ADR-0001）。论文里未经训练的事后置信度 AUROC 是 0.50，所以主实验的判据包含打分器 AUROC 不低于 0.6。
- rubric 依赖任务类型。HotPotQA 赛道需要另一版 rubric。
- 「换成每题一份 rubric」和「换成独立 judge」是以后的对照项。

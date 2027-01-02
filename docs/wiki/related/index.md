---
type: index
title: Cygnus 相关论文库
description: 围绕 RLCR 奖励、按需置信度、独立打分段、GRPO 优化与健康诊断的一手论文索引。
tags: [rlcr, calibration, policy-optimization, wiki, index]
---

# Cygnus 相关论文库

全库导航见 [统一研究 Wiki 总索引](../index.md)。本库服务于一个目标：找到能改进 RLCR 和按需自评的实验设计，并保留原论文的证据边界。这里不是按引用量排列的书目。收录论文必须能回答一个 Cygnus 的设计问题，或指出一个容易误用的指标。

检索和核对日期为 2026-12-22；P31 于 2027-01-03 增补。2025 年以后的条目以核对的 arXiv 版本为准，未注明会议录的条目不视为已经同行评审。

## 按问题查找

| 项目问题 | 先读 | 对应的 Cygnus 约束 |
| --- | --- | --- |
| Brier 权重能否继续增大 | [奖励与校准](reward-and-calibration.md) | ADR-0002、`docs/wiki/research/spec-125-final-report.md` |
| 双峰奖励的低置信区是否安全 | [奖励函数有效性](reward-and-calibration.md#p01) | ADR-0007 |
| 固定解题段后如何训练自评 | [Rewarding Doubt](confidence-and-scoring.md#p22)、[DCPO](confidence-and-scoring.md#p23) | ADR-0005、ADR-0008、#142、#147 |
| 置信度低 ECE 是否代表能区分错误 | [ECE 边界](reward-and-calibration.md#p07)、[外部 probe](reward-and-calibration.md#p26) | `cygnus/reward/calibration.py`、T10 |
| 独立打分组为何可能缺少有效更新 | [零方差组](policy-optimization.md#p24) | ADR-0008 |
| self-inclusive 基线应否换成 LOO | [策略优化](policy-optimization.md#p15) | #125 的 T4/T5 结论 |
| 异步 rollout 应先纠正什么 | [引擎失配](policy-optimization.md#p20)、[AReaL](policy-optimization.md#p28) | `docs/wiki/research/verl-off-policy-correction.md`、#133 |
| 多样本投票能否替代按需自评 | [同预算聚合](improvement-index.md#i11) | ADR-0005、T10 |
| 哪些想法值得先做实验 | [改进索引](improvement-index.md) | 预注册、同预算双臂与保留指标 |

## 页面

| 页面 | 内容 |
| --- | --- |
| [reward-and-calibration.md](reward-and-calibration.md) | 奖励形状、置信度读出、校准指标、外部 probe，11 篇 |
| [confidence-and-scoring.md](confidence-and-scoring.md) | 独立自评、分离 advantage、采样聚合、自适应停止，11 篇 |
| [policy-optimization.md](policy-optimization.md) | RLOO、GRPO 变体、零方差组、异步失配，9 篇 |
| [improvement-index.md](improvement-index.md) | 改进假设、对照设计、证伪条件与不建议直接采用的做法 |

RLCR 原论文已有独立专库，见 [RLCR wiki](../rlcr/index.md)。本库只把它作为基线，不重复其章节和表格。

## 收录约定

- `Pxx` 是库内稳定编号，便于 issue 和实验配置引用。
- 每条给出原始论文、版本、方法、证据位置、局限和对本项目的启发。
- “论文证据”只陈述原文。“待检验”是 Cygnus 的实验候选，不是原论文结论。
- 数值只在它支持的模型、数据和协议内解释。跨论文不直接比较 ECE 或准确率。
- 新数学主张未被 Cygnus 的 Lean 定理覆盖时，状态保持 `hypothesis`。本次不新增 Lean 定理，也不声称证明了论文结果。
- 新论文先进入本页相应主题，再进入改进索引。重复版本合并，不保留搜索摘要作为来源。

## 覆盖范围与排除

本库收录 31 篇独立论文。选择偏向能改变奖励、打分段或优化实验的方法论文，以及能纠正指标解读的评测论文。它没有穷尽 RLHF、选择性预测或一般不确定性估计。

未展开一般 RLHF、选择性预测和广泛的不确定性估计文献。P13 的语义熵与 P14 的自纠正只承担边界说明，不把采样分布或答案修订误作本项目数值自评的同一对象。

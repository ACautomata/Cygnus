---
type: index
title: Cygnus 统一研究 Wiki 总索引
description: Cygnus 统一研究 wiki 的根索引：研究结论、实验配方、RLCR 原论文笔记、相关工作笔记与校验数据。
tags: [wiki, index, research]
---

# Cygnus 统一研究 Wiki

本库是 Cygnus 的统一研究 wiki，收录研究结论、实验配方、论文笔记与配套校验数据。2026-12-31 起，原 `docs/research/`、`docs/two-arm-recipes.md`、`proofs/docs/research/` 与本库原有的 `rlcr/`、`related/` 统一归入 `docs/wiki/`；架构决策 `docs/adr/` 与代理准则 `docs/agents/` 原地保留（边界见 `docs/agents/document-policy.md`）。

约定：所有主题索引与根索引统一命名为 `index.md`，内容页文件名为 lower-kebab-case；正文中的 `Pxx`/`Ixx`/`Gxx`/`Hxx` 等稳定编号与文件名无关。页面记录的是特定日期与固定 commit/revision 下的证据和结论，引用代码现状时请核对对应 commit。

## 实验方法 / 配方

| 页面 | 内容 |
| --- | --- |
| [two-arm-recipes.md](two-arm-recipes.md) | 验证实验（spec #89）的两臂配方：A 臂论文奖励形状、B 臂双峰奖励形状，控制其余变量一致 |

## 研究结论（`research/`）

分类索引：[research/index.md](research/index.md)。

| 页面 | 内容 |
| --- | --- |
| [research/calibration-surrogate-reward.md](research/calibration-surrogate-reward.md) | Calibration 场景下相较 Brier 更优的代理奖励：正确性锚定 Brier 族（对称 MSCR）的 Lean 形式化、准确率激励边界与 Cygnus 权重方向 |
| [research/rlcr-accuracy-theorem-boundary.md](research/rlcr-accuracy-theorem-boundary.md) | RLCR 准确率与 Theorem 1 的边界：静态共同最优不等于有限训练后的准确率排序结论 |
| [research/rlcr-upstream-metric-alignment.md](research/rlcr-upstream-metric-alignment.md) | 2026-12-11 核对：RLCR 上游源码指标实现与 Cygnus health/评测协议的对齐差异 |
| [research/rubric-rlcr-st-segment-algebra.md](research/rubric-rlcr-st-segment-algebra.md) | ADR-0008 rubric-rlcr-st 分段训练代数的主张—定理记录（`SegmentTraining.lean` 与 ST-C13–ST-C19） |
| [research/spec-57-measurability.md](research/spec-57-measurability.md) | spec #57 可测性表（工单 #64，原 `proofs/docs/research/`）：固定运行产物的测量前提与证据不足边界 |
| [research/spec-125-final-report.md](research/spec-125-final-report.md) | spec #125 最终审计报告（T6 / #131）：T1–T6 交付汇总与“保留奖励并修改估计器”方向及有限原型边界 |
| [research/ticket-2-joint-policy.md](research/ticket-2-joint-policy.md) | T2 联合策略桥梁（工单 #127）：跨信息状态 `G`/`F` 的正确率倒排反例、Lean 证明与保留边界 |
| [research/ticket-10-health-diagnosis-2026-12-11.md](research/ticket-10-health-diagnosis-2026-12-11.md) | T10 health checkpoint 诊断与后续实验设计（2026-12-11，固定运行 `rubric-rlcr-20261209-051727-d035c9c`） |
| [research/verl-off-policy-correction.md](research/verl-off-policy-correction.md) | verl 的 off-policy correction（TIS/RS）与异步训练模式的文档事实整理（2026-12-06 查） |
| [research/verl-server-facts.md](research/verl-server-facts.md) | verl 服务器事实核对（2026-12-07）：verl-das 0.9.0 配置键、reward 接口、异步权重与 DCU 适配限制 |

## RLCR 原论文笔记（`rlcr/`）

主题索引：[rlcr/index.md](rlcr/index.md)（论文 arXiv:2507.16806v2，固定代码 commit `be2624b1`；术语与 `P`/`G` 等编号以各页定义为准）。

| 页面 | 内容 |
| --- | --- |
| [rlcr/paper-overview.md](rlcr/paper-overview.md) | 论文问题、方法一句话、核心贡献、章节地图 |
| [rlcr/terminology-map.md](rlcr/terminology-map.md) | 论文术语 ↔ Cygnus `GLOSSARY.md` 对照表（一致/冲突/缺失） |
| [rlcr/reward-and-theory.md](rlcr/reward-and-theory.md) | 奖励公式（Eq. 8）、proper scoring rules、Theorem 1 与证明条件 |
| [rlcr/log-vs-brier-and-toy.md](rlcr/log-vs-brier-and-toy.md) | log score 失效分析、toy arm 实验、Hotpot 上的 Brier vs log 实证 |
| [rlcr/method-and-protocol.md](rlcr/method-and-protocol.md) | 训练配方、系统 prompt、格式协议、评估协议、论文与代码差异 |
| [rlcr/experiments-hotpotqa.md](rlcr/experiments-hotpotqa.md) | HotPotQA 主结果与 OOD 平均、基线对比解读 |
| [rlcr/experiments-math.md](rlcr/experiments-math.md) | Big-Math 主结果、SFT+RLCR、OOD 准确率崩塌与 prompt 修复 |
| [rlcr/test-time-and-consistency.md](rlcr/test-time-and-consistency.md) | 置信度用于 test-time scaling、自洽性分析 |
| [rlcr/ablations-and-baselines.md](rlcr/ablations-and-baselines.md) | analysis 消融、RL-calibration 基线、classifier 分析 |
| [rlcr/generalization-and-distributions.md](rlcr/generalization-and-distributions.md) | OlMo-2/Qwen3 泛化、置信度分布图 |
| [rlcr/gaps-and-hypotheses.md](rlcr/gaps-and-hypotheses.md) | 空白登记（`Gxx`）、可检验假设（`Hxx`）、对比试验草案与优先级（原型排序） |
| [rlcr/verification-report.md](rlcr/verification-report.md) | 原库交付验收报告：独立事实核查、读者问答、原型复现（对应原 01–11 编号页验收） |

## 相关工作论文笔记（`related/`）

主题索引：[related/index.md](related/index.md)（按项目问题查找与 `Pxx`/`Ixx` 稳定编号说明见该页）。

| 页面 | 内容 |
| --- | --- |
| [related/reward-and-calibration.md](related/reward-and-calibration.md) | 奖励形状、置信度读出、校准指标、外部 probe，11 篇（稳定编号 `Pxx`） |
| [related/confidence-and-scoring.md](related/confidence-and-scoring.md) | 独立自评、分离 advantage、采样聚合、自适应停止，11 篇（稳定编号 `Pxx`） |
| [related/policy-optimization.md](related/policy-optimization.md) | RLOO、GRPO 变体、零方差组、异步失配，9 篇（稳定编号 `Pxx`） |
| [related/improvement-index.md](related/improvement-index.md) | 改进假设、对照设计、证伪条件与不建议直接采用的做法（稳定编号 `Ixx`） |

## 校验数据（`rlcr/data/`）

以下 JSON 为 `rlcr/` 各页引用的数据文件，均已在 2026-12-31 由 snake_case 改名为 kebab-case：

- [rlcr/data/paper-tables.json](rlcr/data/paper-tables.json)：从 arXiv LaTeX 源码提取的论文表格程序化副本（原 `paper_tables.json`）。
- [rlcr/data/prototype-results.json](rlcr/data/prototype-results.json)：论文表格数值恒等式与报告数字的原型核对结果（原 `prototype_results.json`）。
- [rlcr/data/claim-verification.json](rlcr/data/claim-verification.json)：候选论断固定种子抽样核验记录（原 `claim_verification.json`）。

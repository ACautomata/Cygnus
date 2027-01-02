---
type: index
title: 研究结论索引
description: Cygnus 统一研究 wiki 的研究结论与审计记录分类索引，含原 docs/research 与原 proofs/docs/research 迁入页面。
tags: [research, wiki, index]
---

# 研究结论索引

本目录收录 Cygnus 的研究结论、证明边界、指标/环境核对与 spec/工单审计报告。全库总索引见 [docs/wiki/index.md](../index.md)。

2026-12-31 起，原 `docs/research/` 全部页面与原 `proofs/docs/research/spec57-measurability.md` 统一归入本目录；文件名统一为 lower-kebab-case（工单前缀规范为 `ticket-N-` 或 `spec-N-`，日期为 `YYYY-MM-DD`）。

## 页面导航

| 页面 | 内容 |
| --- | --- |
| [calibration-surrogate-reward.md](calibration-surrogate-reward.md) | Calibration 场景下相较 Brier 更优的代理奖励：正确性锚定 Brier 族（对称 MSCR）的 Lean 形式化、准确率激励边界与 Cygnus 权重方向 |
| [rlcr-accuracy-theorem-boundary.md](rlcr-accuracy-theorem-boundary.md) | RLCR 准确率与 Theorem 1 的边界：区分静态共同最优和有限训练后的准确率比较 |
| [rlcr-upstream-metric-alignment.md](rlcr-upstream-metric-alignment.md) | 2026-12-11 核对的 RLCR 上游指标实现与 Cygnus 协议对齐差异 |
| [rubric-rlcr-st-segment-algebra.md](rubric-rlcr-st-segment-algebra.md) | ADR-0008 rubric-rlcr-st 分段训练代数的主张—定理记录（含 PromptComparison ST-C13–ST-C19） |
| [spec-57-measurability.md](spec-57-measurability.md) | spec #57 可测性表（工单 #64）：固定运行产物上有值、证据不足与不适用测量前提逐项登记（原 `proofs/docs/research/`） |
| [spec-125-final-report.md](spec-125-final-report.md) | spec #125 最终审计报告（T6 / #131）：T1–T6 汇总与“保留奖励并修改估计器”首选方向 |
| [ticket-2-joint-policy.md](ticket-2-joint-policy.md) | T2 联合策略桥梁（工单 #127）：跨联合策略正确率倒排的 Lean 证明、反例与信息状态边界 |
| [ticket-10-health-diagnosis-2026-12-11.md](ticket-10-health-diagnosis-2026-12-11.md) | T10 health checkpoint 诊断与后续实验设计（2026-12-11，固定 revision 与运行目录） |
| [verl-off-policy-correction.md](verl-off-policy-correction.md) | verl off-policy correction（TIS/RS）与 V1 异步训练模式的文档事实（2026-12-06 查） |
| [verl-server-facts.md](verl-server-facts.md) | 服务器 verl-das `0.9.0` 源码事实核对（2026-12-07，配置键、reward 接口、异步权重与 DCU 适配） |

## 相邻主题

- 验证实验配方：[two-arm-recipes.md](../two-arm-recipes.md)
- 论文定理原文与机制对照：[RLCR 原论文 wiki](../rlcr/index.md)
- 改进假设与相关工作文献：[相关论文库](../related/index.md)
- 证明包、定理清单与 TeX 推导：引用仓库内 `proofs/README.md`（证明代码与 TeX 保留在 `proofs/`）

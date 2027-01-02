---
type: experiment
title: 模型泛化与置信度分布
description: RLCR 在 OlMo-2-7B-Instruct 与 Qwen3-8B 上的复现趋势，以及 RLCR/RLVR/分类器的置信度直方图与逐题方差分析。
tags: [generalization, olmo, qwen3, confidence-distribution]
---

# 模型泛化与置信度分布

出处：附录 *Generalization to other Models*（tex L1963–2048，表 `tab:app-olmo`、`tab:app-qwen`）、附录 *Confidence Distributions*（tex L2083–2204，图 `fig:in-distribution-confidence-distributions`、`fig:ood-confidence-distributions`、`fig:within_question_conf_distribution_fig`）。

## 1. 跨模型泛化

### OlMo-2-7B-Instruct（`tab:app-olmo`，tex L1966–1999）

在 HotPotQA-Modified 上训练；超参与 Qwen2.5-7B 相同，因时间限制只训练 **0.5 epoch**。

| Method | HotpotQA Acc | AUROC | Brier | ECE | OOD Acc | AUROC | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 16.4 | 0.55 | 0.78 | 0.79 | 47.8 | 0.56 | 0.48 | 0.48 |
| RLVR | **61.7** | 0.51 | 0.38 | 0.38 | **50.8** | 0.53 | 0.48 | 0.48 |
| **RLCR (ours)** | 61.3 | **0.58** | **0.24** | **0.09** | 49.3 | **0.65** | **0.22** | **0.20** |

趋势与主结果一致：RLCR 与 RLVR 准确率相当，校准显著更好；但绝对校准数值仍较高（Hotpot ECE 0.09，OOD 0.20）。

### Qwen3-8B（`tab:app-qwen`，tex L2002–2047）

| Method | HotpotQA Acc | AUROC | Brier | ECE | OOD Acc | AUROC | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 61.1 | 0.53 | 0.35 | 0.34 | 62.8 | 0.59 | 0.28 | 0.28 |
| RLVR | **62.7** | 0.53 | 0.36 | 0.36 | 65.5 | 0.62 | 0.28 | 0.29 |
| **RLCR (ours)** | 61.8 | **0.58** | **0.28** | **0.23** | **65.6** | **0.71** | **0.17** | **0.17** |

RLCR 在 Qwen3 上分布内与 OOD 的校准指标都优于 RLVR，OOD 准确率相当或略高（65.6 vs 65.5）。

## 2. 置信度分布（跨输入）

图 `fig:in-distribution-confidence-distributions`（分布内 HotpotQA）与 `fig:ood-confidence-distributions`（OOD 6 数据集平均）把 10-bin 校准图与置信度频数直方图叠加，讨论见 tex L2087–2173：

- **RLCR（分布内）**：置信度利用全范围，0.4–0.8 有明显质量，低、高区间也有非平凡使用；逐 bin 准确率曲线贴合理想对角线。说明置信度是 input-dependent 而非坍缩为单一准确率值。
- **RLVR（分布内）**：几乎全部预测集中在 0.9–1.0，低区间几乎没有；置信度均匀且过自信。
- **RLVR+BCE Classifier**：准确率曲线比 RLVR 更接近对角线，但置信度分布强右偏，仍不如 RLCR 分散。
- **OOD**：RLVR 仍把置信度压到 0.9–1.0 附近，例如 verbalized confidence 0.8–0.9 的预测平均准确率只有约 0.3；BCE 分类器略有改善；RLCR 在 0–1 全范围有健康分布，逐 bin 准确率曲线最接近理想。

## 3. 逐输入置信度变异性

图 `fig:within_question_conf_distribution_fig`（tex L2175–2204）：

- **Answer-conditioned** `p(c|x, y, a)`：固定问题+解答+答案，采样 N=16 条 analysis/CoT 轨迹，计算置信度标准差。
- **Answer-independent** `p(c|x)`：同一问题采样 N=16 条完整 CoT（含不同推理路径、可能不同答案），计算置信度标准差。

结果：answer-independent 分布显著更靠右（不同推理轨迹间置信度变异性更大）；answer-conditioned 更窄但仍有非零展宽。论文据此说明置信度既随输入变化（不是全局常数），又对固定答案保持相对稳定。

## 对改进与对比试验的含义

1. 置信度直方图（分布形状）+ per-bin 准确率曲线是区分「真正分散的校准」与「全报 1.0 的假校准」的关键报告量；Cygnus 的 `置信度双峰` 词条也强调不能只看误差平方双峰。
2. OlMo-2 只训练 0.5 epoch，绝对数值不宜直接与 Qwen 主结果对比；若要在本地复现跨模型结论，应固定步数/epoch。
3. Qwen3-8B OOD AUROC 0.71 是论文最高之一，可作为后续改进的更强基线模型候选。

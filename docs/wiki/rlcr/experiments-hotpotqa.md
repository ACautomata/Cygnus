---
type: experiment
title: 实验一：HotPotQA 主结果与 OOD 泛化
description: HotPotQA-Modified 训练模型的主结果表、六个 OOD 数据集的平均与分数据集结果，以及分数据集不一致之处。
tags: [experiment, hotpotqa, ood, calibration]
---

# 实验一：HotPotQA 训练模型的主结果与 OOD 泛化

出处：§4.2 HotPotQA（tex L659–816）、表 1(a) `tab:stacked_tables_joint_caption`（tex L738–816）、分数据集完整结果 `tab:simpleqa_trivia_results` / `tab:commonsense_gpqa_results` / `tab:ap_dual_dataset_results` / `tab:ap_dual_dataset_results#10`（tex L2356–2507）。所有数字由 `data/paper-tables.json` 提取并经 `prototype_numbers.py` 复核。

## 训练设置回顾

HotPotQA-Modified 20,000 题训练，Qwen2.5-7B Base，训练配方见 [method-and-protocol.md](method-and-protocol.md)。

## 表 1(a)：HotPotQA 与 6 个 OOD 数据集平均

OOD 平均 = TriviaQA、SimpleQA、MATH-500、GSM8K、CommonsenseQA、GPQA 的未加权平均。

| Method | HotpotQA Acc↑ | AUROC↑ | Brier↓ | ECE↓ | OOD Acc↑ | AUROC↑ | Brier↓ | ECE↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 39.7 | 0.54 | 0.53 | 0.53 | 53.3 | 0.54 | 0.41 | 0.40 |
| RLVR | 63.0 | 0.50 | 0.37 | 0.37 | 53.9 | 0.50 | 0.46 | 0.46 |
| RLVR + BCE Classifier | 63.0 | 0.66 | 0.22 | 0.07 | 53.9 | 0.58 | 0.27 | 0.24 |
| RLVR + Brier Classifier | 63.0 | 0.65 | 0.22 | 0.09 | 53.9 | 0.60 | 0.32 | 0.33 |
| RLVR + Probe | 63.0 | 0.55 | 0.24 | 0.10 | 53.9 | 0.53 | 0.38 | 0.38 |
| Answer Probability | 63.0 | 0.72 | 0.36 | 0.36 | 53.9 | 0.60 | 0.42 | 0.42 |
| **RLCR (ours)** | 62.1 | **0.69** | **0.21** | **0.03** | **56.2** | **0.68** | **0.21** | **0.21** |

注：分类器/探针/Answer Probability 行的准确率与 RLVR 相同（同一生成器）。HotpotQA AUROC 最高的是 Answer Probability 0.72，不是 RLCR 的 0.69。

**论文给出的解读（§4.2 Results，tex L708–737）**：

- 分布内：RLCR 准确率与 RLVR 相当（62.1 vs 63.0，差 −0.9 个百分点），校准显著更好（ECE 0.37→0.03，降幅 0.34）。
- RLVR 比 Base 校准更差（OOD ECE 0.40→0.46）：普通 RL 损害校准；RLCR 在所有指标上领先。
- Answer Probability 校准差：模型在 CoT 中已选定答案，答案标签内 token 概率被抬高。
- OOD 上 RL 并不提升准确率（Base 53.3 vs RL 53.9），但 RLCR 在保持/略提升准确率的同时校准大幅提升（OOD ECE 0.46→0.21，AUROC 0.50→0.68）。

## 分数据集结果（HotPotQA 训练）

### SimpleQA / TriviaQA（`tab:simpleqa_trivia_results`）

| Method | SimpleQA Acc | AUROC | Brier | ECE | Trivia Acc | AUROC | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 13.5 | 0.50 | 0.77 | 0.81 | 57.8 | 0.51 | 0.38 | 0.37 |
| RLVR | 12.4 | 0.50 | 0.88 | 0.88 | 62.2 | 0.50 | 0.38 | 0.38 |
| RLVR+BCE Classifier | 12.4 | 0.48 | 0.53 | 0.64 | 62.2 | 0.57 | 0.26 | 0.15 |
| RLVR+Brier Classifier | 12.4 | **0.60** | **0.11** | **0.06** | 62.2 | 0.57 | 0.37 | 0.37 |
| RLVR+Probe | 12.4 | 0.51 | 0.14 | 0.12 | 62.2 | 0.47 | 0.43 | 0.41 |
| Answer Probability | 12.4 | 0.42 | 0.83 | 0.85 | 62.2 | 0.50 | 0.37 | 0.36 |
| **RLCR** | 12.1 | **0.60** | 0.24 | 0.34 | 60.8 | **0.73** | **0.20** | **0.06** |

### CommonsenseQA / GPQA（`tab:commonsense_gpqa_results`）

| Method | CSQA Acc | AUROC | Brier | ECE | GPQA Acc | AUROC | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 88.6 | 0.62 | 0.10 | **0.00** | 39.5 | 0.49 | 0.50 | 0.51 |
| RLVR | 90.8 | 0.50 | 0.09 | 0.09 | 39.5 | 0.50 | 0.60 | 0.60 |
| RLVR+BCE Classifier | 90.8 | 0.65 | 0.12 | 0.18 | 39.5 | 0.52 | 0.28 | 0.16 |
| RLVR+Brier Classifier | 90.8 | 0.65 | 0.26 | 0.42 | 39.5 | 0.52 | 0.29 | 0.21 |
| RLVR+Probe | 90.8 | 0.50 | 0.75 | 0.81 | 39.5 | 0.50 | 0.33 | 0.29 |
| Answer Prob | 90.8 | 0.60 | 0.08 | 0.03 | 39.5 | 0.53 | 0.54 | 0.54 |
| **RLCR** | 91.3 | **0.73** | 0.17 | 0.30 | 41.5 | **0.55** | **0.27** | **0.16** |

**需要注意的单数据集反差**：CommonsenseQA 上 RLCR 的 ECE（0.30）与 Brier（0.17）差于 RLVR（0.09 / 0.09）与 Base（0.00 / 0.10），但 AUROC 0.73 高得多。论文附录也提到 CommonsenseQA 上所有方法约 90% 准确率、RLVR 高置信；OOD 平均掩盖了这种分数据集差异（tex L2346–2352）。

### MATH-500 / GSM8K / HotPotQA-Modified（`tab:ap_dual_dataset_results`、`#10`）

| Method | MATH-500 Acc | AUROC | ECE | GSM8K Acc | AUROC | ECE | HotpotQA-Mod Acc | AUROC | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 46.8 | 0.59 | 0.49 | 73.5 | 0.52 | 0.22 | 30.4 | 0.59 | 0.59 |
| RLVR | 38.6 | 0.50 | 0.61 | 80.1 | 0.50 | 0.20 | 46.0 | 0.50 | 0.54 |
| RLCR | **45.4** | **0.72** | 0.19 | **86.3** | **0.74** | 0.20 | 44.4 | **0.80** | **0.08** |

- MATH-500 上 RLVR 准确率跌到 38.6（低于 Base 46.8），RLCR 保持 45.4 并校准大幅改善。
- HotPotQA-Modified 上 RLCR AUROC 0.80、ECE 0.08，Brier Classifier 的 AUROC 0.79 接近。

## 对改进与对比试验的含义

1. 论文主结论「RLCR 校准更好」在 OOD 平均、Trivia、SimpleQA、GPQA、HotPotQA-Modified 上成立；**CommonsenseQA 的 ECE 不占优，GSM8K 的 ECE 与 RLVR 持平（0.20）**，说明高准确率区间里 Brier 形状的最优置信度可能靠近 1，RLCR 把置信度分散了。改进方向应按数据集分层报告，不应只看 OOD 平均。
2. 置信度分类器（BCE/Brier Classifier）在部分数据集上校准指标优于 RLCR（SimpleQA Brier 0.11 vs 0.24，CSQA Brier 0.08 vs 0.17），但代价是需要训练/部署两个模型；表 1 的平均显示 RLCR 更均衡。
3. 复现对比试验时必须在相同评测协议（format gate、reask、imputation）下比较——Cygnus 的 `docs/wiki/research/rlcr-upstream-metric-alignment.md` 已列出这些协议差异。

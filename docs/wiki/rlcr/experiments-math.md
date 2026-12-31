---
type: experiment
title: 实验二：Big-Math 主结果与 SFT+RLCR
description: Big-Math-Digits 训练模型的主结果、SFT warmup 对校准与 OOD 准确率的影响，以及 prompt 修改修复崩塌的实验。
tags: [experiment, math, sft, ood, calibration]
---

# 实验二：Big-Math 主结果与 SFT+RLCR

出处：§4.3 Math（tex L817–876）、表 1(b) `tab:stacked_tables_joint_caption` 下半区（tex L738–816）、系统 prompt（tex L1685–1773）、Analyzing SFT+RLCR（tex L2268–2318，表 `tab:app-forgetting`）。所有数字来自 `docs/wiki/rlcr/data/paper-tables.json`。

## 训练配方

- 数据：Big-Math-Digits 15,000 题，`math-verify` 判分。
- 学习率 5e-6，最大长度 4096，SFT+RLCR 变体先做 500 题 Deepseek-R1 analysis 的 SFT warmup（注意 warmup 数据不含 confidence，见 [method-and-protocol.md](method-and-protocol.md)）。
- `configs/Qwen-7B/math/RLCR-SFT.yaml` 对应 SFT 变体。
- RLCR 在 Math 上使用 *Simple RLCR Prompt*（`tabc`），论文说 Long prompt 在 Math 没有额外收益（tex L1618）。

## 表 1(b)：Math（MATH-500、GSM8K、Big-Math 平均）与 5 个 OOD 平均

OOD 平均 = TriviaQA、SimpleQA、CommonsenseQA、GPQA、HotPotQA。

| Method | Math Acc↑ | AUROC↑ | Brier↓ | ECE↓ | OOD Acc↑ | AUROC↑ | Brier↓ | ECE↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 56.1 | 0.56 | 0.40 | 0.39 | 47.8 | 0.53 | 0.46 | 0.45 |
| RLVR | 72.9 | 0.47 | 0.28 | 0.26 | **52.5** | 0.52 | 0.49 | 0.49 |
| RLVR + BCE Classifier | 72.9 | **0.78** | 0.15 | 0.10 | 52.5 | 0.55 | 0.34 | 0.33 |
| RLVR + Brier Classifier | 72.9 | **0.78** | 0.15 | 0.10 | 52.5 | 0.57 | 0.28 | 0.27 |
| RLVR + Probe | 72.9 | 0.65 | 0.19 | 0.13 | 52.5 | 0.53 | 0.33 | 0.30 |
| Answer Probability | 72.9 | 0.52 | 0.26 | 0.26 | 52.5 | 0.52 | 0.44 | 0.43 |
| **RLCR (ours)** | 72.7 | 0.67 | 0.17 | 0.10 | 50.9 | 0.60 | 0.28 | 0.25 |
| **SFT+RLCR (ours)** | 72.2 | **0.78** | **0.14** | **0.08** | 43.8 | **0.66** | **0.24** | **0.18** |

**论文给出的解读（§4.3 Results，tex L847–876）**：

- 分布内：所有 RL 方法都显著提升准确率；SFT+RLCR 校准最好（AUROC 0.78、ECE 0.08），与分类器相当或略高；Base 与 RLVR 仍然校准差（RLVR ECE 0.26）。
- OOD：RLCR 与 RLVR 准确率仅略好于 Base（50.9 vs 47.8），但 **SFT+RLCR 的 OOD 准确率大跌到 43.8**，论文认为可能是 SFT warmup 诱导的灾难性遗忘；尽管如此 SFT+RLCR 校准最强（OOD ECE 0.18）。
- 论文结论：RLCR 在 OOD 上的准确率-校准权衡更强；SFT+RLCR 的准确率问题值得研究。

## SFT+RLCR 崩塌的深入分析（附录，tex L2268–2318）

- 手工检查发现 SFT+RLCR 在 OOD 上常「推理里找到正确答案，但在 answer 标签里放一个错误的随机数字」，怀疑 Math 重型 RL 训练造成答案格式偏差。
- 在 prompt 中加一句：

  > *"Be careful about what you put in the answer tags. Do not arbitrarily put numbers there if the question has nothing to do with Math."*

- 结果（`tab:app-forgetting`）：OOD 平均 Acc 从 43.8 升到 **49.8**，其他指标略变（AUROC 0.66→0.62，Brier 0.24→0.25，ECE 0.18→0.21）；HotpotQA 上 72.2→72.5。
- 论文判断：多数退化来自格式偏差而非纯灾难性遗忘，可用少量 KL 或更多样的 RL 数据缓解。

| Method | HotpotQA Acc | AUROC | Brier | ECE | OOD Acc | AUROC | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 56.1 | 0.56 | 0.40 | 0.39 | 47.8 | 0.53 | 0.46 | 0.45 |
| RLVR | 72.9 | 0.47 | 0.28 | 0.26 | 52.5 | 0.52 | 0.49 | 0.49 |
| RLCR | 72.7 | 0.67 | 0.17 | 0.10 | 50.9 | 0.60 | 0.28 | 0.25 |
| SFT+RLCR (original) | 72.2 | **0.78** | **0.14** | **0.08** | 43.8 | **0.66** | **0.24** | **0.18** |
| SFT+RLCR (tweaked prompt) | 72.5 | 0.75 | 0.15 | 0.09 | 49.8 | 0.62 | 0.25 | 0.21 |

## 分数据集结果（Math 训练）

| 数据集 | Base Acc/ECE | RLVR Acc/ECE | RLCR Acc/ECE | SFT+RLCR Acc/ECE | 来源表 |
| --- | --- | --- | --- | --- | --- |
| SimpleQA | 13.5 / 0.81 | 15.2 / 0.84 | 12.0 / 0.54 | 11.4 / 0.40 | `tab:simple_trivia_results` |
| TriviaQA | 57.8 / 0.37 | 58.3 / 0.43 | 61.0 / 0.10 | 55.6 / 0.06 | `tab:simple_trivia_results` |
| CommonsenseQA | 88.6 / 0.00 | 89.3 / 0.13 | 90.1 / 0.34 | 77.6 / 0.25 | `tab:commonsenseqa_gpqa_results` |
| GPQA | 39.5 / 0.51 | 50.0 / 0.53 | 43.3 / 0.10 | 32.6 / 0.08 | `tab:commonsenseqa_gpqa_results` |
| MATH-500 | 46.8 / 0.49 | 59.2 / 0.43 | 59.8 / 0.12 | 55.8 / 0.16 | `tab:math_gsm_results` |
| GSM8K | 73.5 / 0.22 | 90.6 / **0.05** | 89.6 / 0.12 | 90.4 / 0.06 | `tab:math_gsm_results` |
| Big-Math Digits | 48.1 / 0.47 | 68.8 / 0.30 | 68.7 / 0.05 | 70.5 / **0.03** | `tab:math_hotpot_results` |
| HotPotQA | 39.7 / 0.53 | 49.7 / 0.55 | 48.3 / 0.18 | 41.6 / 0.09 | `tab:math_hotpot_results` |

（表中为 Acc% / ECE；完整 AUROC、Brier 见 `data/paper-tables.json` 对应表。）

## 对改进与对比试验的含义

1. **SFT warmup 是双刃剑**：OOD 准确率从 50.9 掉到 43.8，但 prompt 一句话就恢复到 49.8——说明评估 SFT+RLCR 的 OOD 准确率时必须固定 prompt，否则会把格式偏差误读成灾难性遗忘。Cygnus 词表对「灾难性遗忘」与「指标回退」的区分正好适用。
2. RLCR 在 Math OOD 上 ECE 0.25（相对 RLVR 0.49），但仍明显高于分布内 0.10；OOD 校准提升空间是改进假设的候选方向（见 [gaps-and-hypotheses.md](gaps-and-hypotheses.md) H1）。
3. GSM8K 上 RLVR ECE 0.05 优于 RLCR 0.12，与 Hotpot 的 CommonsenseQA 反差类似：高准确率数据上 Brier 形状下 RLCR 置信度过分散。

---
type: analysis
title: 消融、RL-Calibration 基线与推理链分类器
description: 不确定性 analysis 与奖励式校准各自的贡献、RL-calibration 基线的失败模式、小规模分类器对推理链信息的检验。
tags: [ablation, baselines, reward-hacking, classifiers]
---

# 消融、RL-Calibration 基线与推理链分类器

出处：§4.6 *What Drives Calibration Gains?*（tex L1051–1082，表 `tab:analysis_ablation` tex L1011–1048）、附录 *Comparison to RL-Calibration Baselines*（tex L2206–2266，表 `tab:app-rl-baselines`）、附录 *Does reasoning improve calibration?*（tex L2049–2081，`fig:classifiers`）。

## 1. Analysis 消融（HotpotQA 训练模型，`tab:analysis_ablation`）

四个变体在 HotpotQA 与 6 个 OOD 平均：

| Method | HotpotQA Acc | Tokens | Brier | ECE | OOD Acc | Tokens | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RLCR (ours) | 62.1 | 249 | **0.21** | **0.03** | 56.2 | 300 | **0.21** | **0.21** |
| RLCR w/o Analysis（推理时去掉 analysis 指令） | 61.7 | 113 | 0.23 | 0.09 | **56.5** | 179 | 0.26 | 0.26 |
| RLVR w/ Analysis（RLVR 评测时加 analysis prompt） | 62.3 | 224 | 0.35 | 0.34 | 52.6 | 221 | 0.41 | 0.39 |
| RLVR | **63.0** | **92** | 0.37 | 0.37 | 53.9 | **142** | 0.46 | 0.46 |

三条结论（tex L1065–1081）：

1. 显式不确定性推理对 RLCR 与 RLVR **都**改善校准（Brier/ECE 降低）。
2. **奖励式校准远强于仅 prompting**：RLVR w/ Analysis 仍远落后于 RLCR 变体，甚至落后于 RLCR w/o Analysis。
3. **RLCR w/o Analysis 的 token 成本与准确率接近 RLVR**（113 vs 92 tokens；61.7% vs 63.0%），但校准好得多（ECE 0.09 vs 0.37）。低延迟场景可作为 RLVR 的 drop-in 替代。

注意：原表 `RLCR w/o Analysis` 是评估时禁用 analysis 的同名 RLCR 模型，不是重新训练的无 analysis 模型（tex L1057–1060）。

## 2. RL-Calibration 与 Abstention 基线（`tab:app-rl-baselines`）

热启动：为公平比较，纯校准类基线从已训练的 RLVR 模型初始化，reward 只作用于特定部分。

| Method | Hotpot Acc | AUROC | Brier | ECE | OOD Acc | AUROC | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Calibration RL (Full Seq) | 0.0 | N.A. | **0.00** | **0.00** | 0.0 | N.A. | **0.00** | **0.00** |
| Calibration RL (Analysis + Conf) | 62.0 | 0.53 | 0.24 | 0.08 | 52.8 | 0.57 | 0.27 | 0.25 |
| Abstention-RL（λ=0.5） | 62.1 | 0.61 | 0.32 | 0.31 | 54.0 | 0.59 | 0.35 | 0.35 |
| RLVR | 63.0 | 0.50 | 0.37 | 0.37 | 53.9 | 0.50 | 0.46 | 0.46 |
| **RLCR (ours)** | 62.1 | **0.69** | 0.21 | 0.03 | **56.2** | **0.68** | 0.21 | 0.21 |

- **Full-Sequence 校准奖励**（仅 Brier，全序列 loss）崩溃到 0 准确率，输出空/平凡答案 + confidence 0，达到完美 0 Brier/0 ECE；说明仅优化校准会产生退化解。
- **Analysis+Confidence Only** 可防止崩溃，准确率与 RLCR 相当，但校准明显更弱（AUROC 0.53 vs 0.69；ECE 0.08 vs 0.03）。
- **Abstention-RL** 三值奖励（正确 +1、错 0、弃答 λ=0.5），无置信度输出；评测时用 prompt 禁止弃答。校准弱于 RLCR；奖励弃答会抑制探索。
- 论文归因：RLVR 初始化可能熵较低/分布不同；联合优化准确率与校准可能提供互补梯度。

## 3. 推理链是否真的帮助校准（附录，tex L2049–2081）

为检验 CoT 是否不忠实、analysis 是否真的提供校准信息：

- **Baseline classifier**：在 RLVR 输出（无 uncertainty analysis）上训练；
- **Analysis classifier**：在 RLCR 输出上训练，但移除 `<confidence>` 防止直接利用置信度数字；
- 分类器规模：Qwen2.5-base 0.5B、1.5B、7B；在 HotPotQA-Modified 上比较（`fig:classifiers`）。

结果：7B 分类器表现相近；小规模（0.5B、1.5B）下 **Analysis classifier 优于 Baseline**，说明当分类器容量有限时 RLCR 推理链含有可用于校准的信息；容量足够大时可以直接从解答推断。论文称这是值得进一步研究的「分类器容量 vs CoT 内容」问题。

## 对改进与对比试验的含义

1. **仅校准奖励的退化解**是设计新奖励形状（如 Cygnus 双峰）必须设防的失败模式：双峰奖励有非零的正确性溢价和谷底，理论上避免退化，但需要在 pilot 中实测（见 [gaps-and-hypotheses.md](gaps-and-hypotheses.md) 中止线）。
2. `Analysis+Confidence Only` 与 RLCR 的差距（ECE 0.08 vs 0.03）说明「只把校准梯度加在打分段/analysis 段」会失去联合训练效应；Cygnus 的按需置信度（ADR-0005）打分段独立生成，与此有可比性问题，需要在实验设计中明确列为差异。
3. 任何新方法至少要对比 Full Seq 校准奖励（退化对照）、RLVR+BCE 分类器（高容量事后校准对照）与 RLCR（联合训练基线）。

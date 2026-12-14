---
type: overview
title: 论文概览：Beyond Binary Rewards
description: RLCR 论文（arXiv:2507.16806v2）的问题、方法一句话、主要贡献、章节地图与关键数字速查，附 tex 行号出处。
tags: [rlcr, paper-overview, calibration, uncertainty]
---

# 论文概览：Beyond Binary Rewards

- **标题**：Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty
- **作者**：Mehul Damani\*, Isha Puri\*, Stewart Slocum, Idan Shenfeld, Leshem Choshen, Yoon Kim, Jacob Andreas（MIT；\* 同等贡献）
- **版本**：arXiv:2507.16806v2（2026-05-15），ICLR 2026 投稿版（`\iclrfinalcopy`）；LaTeX 源码 `iclr2026_conference.tex`
- **代码与模型**：<https://rl-calibration.github.io/> → <https://github.com/damanimehul/RLCR>，HF collection `mehuldamani/rlcr-...`；项目主页链接见 tex L140
- **一句话方法**：在 RL 训练推理链时，让模型在推理与答案之后输出数值置信度 `q`，奖励把二值正确性奖励和 Brier score 相加：`R_RLCR = 1{y≡y*} − (q − 1{y≡y*})²`（tex L207–212, L349–352）。

## 论文要回答的两个问题

1. 推理模型能否同时被优化为**正确**且**校准良好**？（tex L165–168）
2. 推理链的内容本身能否提升校准？（tex L169）

## 主要贡献（按论文自述，tex L174–230）

1. **理论**：证明 `R_RLCR`（或任何使用有界 proper scoring rule 的类似奖励）的最优解是「选最可能正确的答案，并报告其正确概率」；无界 log-loss 不满足该性质。
2. **主实验（HotPotQA-Modified / Big-Math-Digits）**：
   - HotPotQA：ECE 从 RLVR 的 0.37 降到 RLCR 的 0.03（摘要写 0.37→0.03；tex L226），准确率相当（62.1% vs 63.0%）。
   - Math：ECE 0.26→0.10（tex L227；表 1(b) RLCR 平均 ECE 0.10），准确率 72.7% vs 72.9%。
   - 校准改善泛化到 OOD（6 个 Hotpot OOD 数据集平均 ECE 0.46→0.21，AUROC 0.50→0.68；表 1(a)），且优于 RLVR+BCE/Brier Classifier、RLVR+Probe、Answer Probability、Base。
3. **置信度可用于 test-time scaling**：max-confidence / confidence-weighted majority vote；置信度集成降低 Brier。
4. **自洽性**：同一答案多次 analysis 给出的置信度方差低；不同答案的置信度之和在分布内接近 1，OOD 仍过自信。
5. **分析**：显式不确定性推理与奖励式校准都贡献于校准（analysis 消融）；reward 比单纯 prompt 更有效；RL-calibration 纯校准基线 Full-Seq 会崩溃。

## 实验对象与方法

| 方法 | 定义 | 出处 |
| --- | --- | --- |
| Base | Qwen2.5-7B Base，用 Simple Confidence Prompt | §4.1，tex L554–560 |
| RLVR | 仅二值正确性奖励，`<think>`/`<answer>` 协议 | §4.1，tex L560–561 |
| RLVR + BCE/Brier Classifier | 用 RLVR 输出训练的 7B 分类器（init 自 Base） | §4.1，tex L562–574 |
| RLVR + Probe | 末层隐状态线性探针 | §4.1，tex L576–579 |
| Answer Probability | 答案 token 平均概率 | §4.1，tex L581–584 |
| RLCR (ours) | 二值奖励 + Brier 项 | §4.1，tex L585–586 |
| SFT+RLCR | Math 上先用 Deepseek-R1 生成的 analysis 做 500 题 SFT warmup | §4.2，tex L823–828 |

评测指标：Accuracy、AUROC、Brier、ECE（10 bins），定义见 tex L591–638。

## 章节地图

| 论文部分 | 内容 | tex 行号 |
| --- | --- | --- |
| §1 Introduction | 动机与贡献 | 157–235 |
| §2 Preliminaries | RLVR、proper scoring rules（log/Brier/spherical） | 236–301 |
| §3 Method | `R_RLCR`、Theorem 1 | 302–499 |
| §4 Experiments | 设置、HotPotQA、Math、TTS、自洽性、消融 | 500–1082 |
| §5 Related Work | 四类置信度估计 | 1083–1153 |
| §6 Conclusion | 总结与局限 | 1154–1158 |
| 附录：Proof of Theorem 1 | 证明、有界/无界 proper scoring rule 讨论 | 1215–1584 |
| 附录：Experimental Setup / System Prompts / LLM Usage | 训练与评估数据/细节、系统 prompts、LLM 使用声明 | 1585–1779 |
| 附录：Comparing Log Score and Brier Score | 直觉、Toy arm 实验、Hotpot 上的 Brier vs log | 1780–1962 |
| 附录：Generalization / Does reasoning improve calibration / Confidence Distributions | OlMo-2、Qwen3、推理链分类器、置信度分布图 | 1963–2205 |
| 附录：Comparison to RL-Calibration Baselines / Analyzing SFT+RLCR | 基线与 SFT+RLCR 崩塌分析 | 2206–2319 |
| 附录：HotPot Training Results / Full Results | 训练曲线；按数据集完整结果表 | 2320–2772 |
| 附录：Examples | SimpleQA、HotPotQA-Modified、Math 示例 | 2773–3127 |

## 关键数字速查（均来自提取表 `data/paper_tables.json`）

| 数字 | 值 | 来源 |
| --- | --- | --- |
| HotPotQA RLCR ECE / Brier / AUROC / Acc | 0.03 / 0.21 / 0.69 / 62.1% | Table 1(a) |
| HotPotQA RLVR ECE / Brier / AUROC / Acc | 0.37 / 0.37 / 0.50 / 63.0% | Table 1(a) |
| HotPotQA RLCR OOD 平均 ECE / AUROC / Acc | 0.21 / 0.68 / 56.2% | Table 1(a) |
| Math RLCR ECE / AUROC / Acc | 0.10 / 0.67 / 72.7% | Table 1(b) |
| Math RLVR ECE / AUROC / Acc | 0.26 / 0.47 / 72.9% | Table 1(b) |
| SFT+RLCR Math OOD Acc | 43.8%（prompt 修改后 49.8%） | Table 1(b), tab:app-forgetting |
| HotPotQA RLCR-Log Acc | 59.5% | tab:hotpot-log |
| Calibration RL (Full Seq) Acc | 0.0% | tab:app-rl-baselines |

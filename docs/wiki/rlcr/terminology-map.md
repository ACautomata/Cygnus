---
type: terminology
title: 术语对照：论文 ↔ Cygnus GLOSSARY
description: 把论文用语与 Cygnus GLOSSARY.md 词条逐项对照，标出一致、冲突、缺失三类的映射关系与使用注意事项。
tags: [terminology, glossary, mapping]
---

# 术语对照：论文 ↔ Cygnus GLOSSARY

本页把论文用语与仓库根目录 `GLOSSARY.md` 的词条逐项对照，标出**一致**、**冲突**、**缺失**。目的：后续改进思路与对比试验中不要混用两套词。

## 一致（直接映射）

| 论文术语 | Cygnus 词条 | 说明 |
| --- | --- | --- |
| RLCR (Reinforcement Learning with Calibration Rewards) | **RLCR** | `GLOSSARY.md` 明确指同一论文 arXiv:2507.16806 |
| RLVR (reinforcement learning with verifiable rewards) | **标准 GRPO** | Cygnus 词表注明「它是 RLCR 论文里的 RLVR」 |
| confidence / verbalized confidence `q` | **置信度** | 定义相同：0 到 1 之间、表示解答答案正确的概率 |
| correctness label | **目标值 (Outcome)** | 答案是否正确，1/0 |
| format reward / tag order | **格式 (Format)** | 但注意论文的格式校验覆盖 `tabc` 四标签与 confidence 数值范围；Cygnus 词条只描述解题段 |
| 模型输出的标签集合（`<think><answer><analysis><confidence>`） | **输出协议** | 论文用 `<think> <answer> <analysis> <confidence>`；Cygnus 描述为调用方依赖的输出结构 |
| accuracy | **目标值** 的正确率（词表未单列 Accuracy 词条） | 评测指标，论文用 Acc. |
| Brier score（评测指标） | **Brier score** | 都是 \(\frac{1}{N}\sum(q_i-c_i)^2\) |
| ECE / AUROC | **校准指标 (Calibration Metric)** | Cygnus 列出 AUROC、Brier score、ECE，与论文评测指标一致 |
| reward hacking（纯校准奖励崩塌） | 无对应词条，概念接近词表提到的「奖励形状」机制 | 见 [log-vs-brier-and-toy.md](log-vs-brier-and-toy.md)、[ablations-and-baselines.md](ablations-and-baselines.md) |

## 部分重叠但含义不同（冲突/需限定）

| 论文用语 | Cygnus 词条 | 冲突点 |
| --- | --- | --- |
| **RLCR reward function**（Eq. 8 `c − (q−c)²`） | **奖励形状 (Reward Shape)** / **奖励** | Cygnus ADR-0002 决定按**论文代码**而非正文 Eq. 8：代码奖励是 `0.5·format + 0.5·c + 0.5·(1 − (c−q)²)`，即 `1 + ½·Eq8`（格式有效时）。引用论文数字时必须说明用哪种写法 |
| **Brier reward / calibration term** `−(q−c)²`（负号方向） | **Brier 项 (Brier Term)** | Cygnus 定义为 `1 − (c − q)²`（越大越好，取 0 到 1 范围）。论文 Eq. 8 中是 `−(q−c)²`（≤0）。两者差 1 的平移，需说明方向 |
| **always-on confidence**（每次响应都带 `<analysis>`、`<confidence>`） | **按需置信度 (On-demand Confidence)** | 直接冲突：ADR-0005 决定 rubric-rlcr 的常规解题响应不新增任何标签，置信度只在调用方显式请求时由单独一轮 rubric 打分产生；论文协议会把输出协议改写，违反 Cygnus 的 **协议兼容** |
| **analysis**（响应内、由 RL 训练出的不确定性推理段） | **打分段 (Scoring Segment)** | 论文的 analysis 是同一响应内的一部分、与解题一起被 RL 优化；Cygnus 打分段是解题之后由同一 policy 单独生成的一轮 rubric 打分，不进入解题段。旧 `rubric-rlcr` 臂（ADR-0001）中打分段 token 不进入训练响应掩码；新 `rubric-rlcr-st` 臂（ADR-0008）把打分段作为独立训练行、以纯 Brier 奖励进入共享 actor 更新的 loss。语义相近但结构、训练路径不同 |
| **uncertainty reasoning prompt** | **rubric 打分 (Rubric Scoring)** | 论文是所有题共用一份长 prompt（含 7 条 guidelines）；Cygnus 是固定全局 rubric 四条检查项 + 四条规则（ADR-0003），且打分器就是 policy 自己（与论文一致） |
| **confidence** 在论文是口头概率估计；Cygnus 区分 | **概率型置信度** vs **判定型置信度** | 论文奖励形状的最优置信度是 `q*=p`，对应 Cygnus **概率型置信度**；Cygnus 双峰奖励（ADR-0007）训练 **判定型置信度**，与论文目标不同类 |
| **「well-calibrated」** | **校准能力 (Calibration Ability)** | Cygnus 定义限定在 rubric 打分路径下的概率型置信度能力；不能直接用于双峰臂 |

## 论文有、Cygnus 词表缺失（需新增词条时可参考）

| 论文术语 | 含义 | 本 wiki 用法 |
| --- | --- | --- |
| proper scoring rule | 期望损失在 `q=p` 时最小的评分规则（Brier、log、spherical） | 中文「恰当评分规则」，保留英文 |
| calibration / overconfidence / hallucination | 校准/过自信/幻觉 | 只做描述，不映射词条 |
| calibration bug | — | 无 |
| max-confidence / confidence-weighted majority vote / best-of-N / majority vote | test-time scaling 算法 | 见 [test-time-and-consistency.md](test-time-and-consistency.md) |
| intra-solution coherence / inter-solution consistency | analysis 采样间置信度稳定性、不同答案置信度之和 ≤1 | 见 [test-time-and-consistency.md](test-time-and-consistency.md) |
| classifier / probe / answer probability | 事后置信度基线 | 见 [experiments-hotpotqa.md](experiments-hotpotqa.md)、[ablations-and-baselines.md](ablations-and-baselines.md) |
| abstention reward / Abstention-RL | 三值奖励（正确 +1、错误 0、弃答 λ） | 见 [ablations-and-baselines.md](ablations-and-baselines.md) |
| SFT warmup | 用 Deepseek-R1 生成的 analysis 对 500 题做 SFT | 见 [experiments-math.md](experiments-math.md) |
| token budget / max completion length | 生成长度上限 | 见 [method-and-protocol.md](method-and-protocol.md) |
| 与论文不一致的 Cygnus 专有词条 | **rubric-rlcr、rubric、检查项、按需置信度、协议兼容、双峰奖励、置信门、判定中心、过渡带宽度、做对溢价、判定型置信度、置信度双峰、灾难性遗忘、指标回退、health check、逐样本审计、复算、证据不足、ties、填补** | 论文没有这些概念或名称不同；引用时以 Cygnus 词条为准 |

## 对照结论（用于讨论改进时的措辞）

1. 与论文主实验对比时，说「论文形状的奖励」并在必要时写明是正文 Eq. 8 还是代码形式（两者正仿射等价，梯度只差倍率，见 ADR-0002）。
2. 论文所说的「calibration」主要是概率型校准；在本仓库讨论双峰奖励时应写「判定型置信度」，避免把 Brier/ECE/AUROC 升降当成双峰臂的目标。
3. 「打分段」不要直接翻译论文的 analysis；论文的 analysis 是 always-on 协议的一部分，而 Cygnus 打分段是按需、独立一轮的生成。

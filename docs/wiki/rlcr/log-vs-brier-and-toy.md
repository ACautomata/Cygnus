---
type: analysis
title: Log Score vs Brier Score 与 Toy Arm 实验
description: log score 校准奖励非单调的闭式分析、toy arm 任务的退化实验以及 HotPotQA 上 Brier 与 log 的实证对比。
tags: [scoring-rule, toy-experiment, log-score, brier]
---

# Log Score vs Brier Score 与 Toy Arm 实验

出处：附录 *Comparing Log Score and Brier Score*（tex L1780–1962），表 `tab:bandit-tasks`（tex L1882）、`tab:hotpot-log`（tex L1939）。数值校验见 `docs/wiki/rlcr/data/prototype-results.json`。

## 直觉（tex L1792–1808）

在输出校准置信度 `q = p_y` 时，两种 reward 的期望为：

```
E_brier[R(y)] = p_y·(1 − (1−p_y)²) + (1−p_y)·(−p_y²)    = p_y²
E_log[R(y)]   = p_y·(1 + log p_y) + (1−p_y)·log(1−p_y)
```

- `E_brier` 在 `p_y` 上严格递增：模型越可能答对，期望奖励越高。
- `E_log` 非单调：`d/dp = log(p/(1−p)) + 1`，在 `p = 1/(e+1) ≈ 0.2689` 处为零；低于该值时期望奖励随 `p` 降低而更高（原型：`p=0.2` 时 −0.3004，`p=0.3` 时 −0.3109）。因此 log-score 下存在区间使「诚实报告低置信的错误答案（甚至弃答）」比「尝试做对」期望奖励更高。
- 原型复现：`brier_vs_log_at_p` 列出 `p=0,0.1,…,1` 的两个期望值；`log-score calibrated-reward derivative vanishes at p = 1/(e+1)` 通过，误差 `2.2e-16`。

## Toy Arm 实验（tex L1809–1912）

**环境**：K=5 臂的预测任务。每个实例从未知概率向量 `p = (p_1..p_5)`（`p_i≥0, Σp_i=1`）采样；提示中给出 `N ~ Unif{0,1,2,3,4,5}` 个 IID 观测 `x_1..x_N`；模型预测下一次抽到的臂 `ŷ` 与置信度 `q∈[0,1]`，也可输出 `-1, q=0` 弃答。贝叶斯最优预测是经验频率最大的臂。

**训练**：RLCR-Brier 与 RLCR-Log 各训练 10,000 个示例，Qwen2.5-7B，训练配置同附录 Additional Training Details，不做 uncertainty reasoning。

**结果**（`tab:bandit-tasks`，tex L1882–1898）：

| Method | Acc. | Brier | ECE |
| --- | --- | --- | --- |
| RLCR-Brier (ours) | **34.4%** | 0.22 | 0.02 |
| RLCR-Log | 0 | **0.00** | **0.00** |

RLCR-Log 收敛到退化解：几乎总输出 `-1` 与 confidence 0，校准指标达到完美 0，但准确率为 0。RLCR-Brier 保持实质预测。样本输出（tex L1901–1911）：
- RLCR-Brier：`<think>Analyzing the frequency of each arm</think><answer>1</answer><confidence>0.25</confidence>`
- RLCR-Log：`<think>Based on the given information, there is no data to predict the next draw.</think><answer>-1</answer><confidence>0</confidence>`

## HotPotQA 上的 Brier vs Log（tex L1914–1962）

在真实 QA 设置中按 HotpotQA RLCR 相同配置训练 RLCR-Log（`tab:hotpot-log`）：

| Method | HotpotQA Acc | AUROC | Brier | ECE | OOD Avg Acc | AUROC | Brier | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RLVR | 63.0% | 0.50 | 0.37 | 0.37 | 53.9% | 0.50 | 0.46 | 0.46 |
| RLCR-Brier (ours) | 62.1% | 0.69 | 0.21 | 0.03 | 56.2% | 0.68 | 0.21 | 0.21 |
| RLCR-Log | 59.5% | 0.68 | 0.22 | 0.07 | 53.6% | 0.67 | 0.22 | 0.21 |

- RLCR-Log 在准确率与校准上都略差于 RLCR-Brier，但**在 HotpotQA 上没有出现 toy 实验中的退化 reward hacking**，仍保持合理准确率。
- 论文结论：log score 可能导致 hacking，但实践中是否出现取决于数据分布与模型规模（tex L1958–1961）。

## 对后续改进的启示（非论文结论）

1. 若改进奖励形状或换 scoring rule，必须检查「正确性—校准」权衡的**单调性条件**：`S(p,1)−S(p,0) ≤ λ`（[reward-and-theory.md](reward-and-theory.md) Lemma 2）；它比「proper」更强。
2. Toy arm 是检验新奖励形状是否发生退化的廉价最小代理环境（K=5、N≤5、10,000 样本），可作为新形状准入测试的一部分。
3. log score 在 HotpotQA 上未见 hacking，说明 toy 环境与真实 QA 分布差异显著；任何以「不会 hacking」为前提的假设都应同时在两类环境测试。

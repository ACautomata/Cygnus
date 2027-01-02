---
type: concept
title: 奖励公式与 Theorem 1（机制）
description: RLCR 奖励 Eq. 8 与官方代码形式的仿射关系、proper scoring rules、Theorem 1 的证明结构与适用边界。
tags: [reward-function, proper-scoring-rule, theorem]
---

# 奖励公式与 Theorem 1（机制）

出处：论文 §2（tex L236–301）、§3 Method（tex L302–499）、附录 Proof of Theorem 1（tex L1215–1584）。数值校验见 `docs/wiki/rlcr/data/prototype-results.json`（17 项检查全部通过）。

## 1. 奖励定义

论文正文 Eq. 8（tex L349–352）：

$$R_{\mathrm{RLCR}}(y,q,y^*) = \mathbb{1}_{y\equiv y^*} - (q - \mathbb{1}_{y\equiv y^*})^2$$

- 做对（`c=1`）时：`R = 1 − (1−q)²`，在 `q=1` 取最大值 1，在 `q=0` 取 0。
- 做错（`c=0`）时：`R = −q²`，在 `q=0` 取最大值 0，在 `q=1` 取 −1。

**与官方代码的关系**（Provenance：`damanimehul/RLCR` commit `be2624b1`，`reward_fns.py:28–112`，`configs/Qwen-7B/hotpot/RLCR.yaml:43–44`）：代码训练时返回的奖励是三部分加权和（格式有效时）：

```
reward = 0.5·format + 0.5·accuracy + 0.5·brier_reward
       = 0.5 + 0.5·c + 0.5·(1 − (c − q)²)
```

即 `reward_code = 1 + ½·R_RLCR(Eq. 8)`（数值原型 `code reward is affine transform of Eq. 8` 最大误差 `1.1e-16`）。Cygnus 的 ADR-0002 规定按代码形式，因此引用论文奖励时需注明写的是 Eq. 8 还是代码形式；组内中心化后的 advantage 只差常数倍率（再加格式项）。

## 2. Proper scoring rules（§2，tex L254–298）

损失方向（越小越好）的 proper scoring rule `S(q, a)` 满足：对任意真实概率 `p`，`E_{a~p} S(p, a) ≤ E_{a~p} S(q, a)`。论文列出：

- **Logarithmic score**：`S(q, a) = −a log q − (1−a) log(1−q)`
- **Brier score**：`S(q, a) = (a − q)²`
- **Spherical score**：`S(q, a) = −(q a + (1−q)(1−a)) / sqrt(q² + (1−q)²)`

## 3. Theorem 1（tex L385–411）

> 对任意预测 `y`，设成功指示量 `1{y≡y*}` 服从 Bernoulli(`p_y`)。则 `R_RLCR` 满足：
> 1. **Calibration incentive**：对任意 `y`，期望奖励 `E R_RLCR(y, q, y*)` 在 `q = p_y` 取最大。
> 2. **Correctness incentive**：在所有已校准的预测 `(y, p_y)` 中，期望奖励由成功概率 `p_y` 最大的预测取得。

### 证明结构（附录，tex L1371–1510）

论文把奖励推广为 `R(c, q) = λ c − S(q, c)`（`λ > 0`），期望奖励 `V(y, q) = λ p_y − [p_y S(q, 1) + (1−p_y) S(q, 0)]`：

- **Lemma 1（Calibration incentive）**：`λ p_y` 不含 `q`，所以 `argmax_q V(y,q) = argmin_q E_c S(q,c)`；由 proper 定义在 `q = p_y` 取最小，当且仅当 `S` proper。
- **Lemma 2（Correctness incentive）**：定义 `W(p) = λ p − [p S(p,1) + (1−p) S(p,0)]`，其导数为 `W'(p) = λ − [S(p,1) − S(p,0)]`，因此 `W` 非降当且仅当对所有 `p∈[0,1]` 有 `S(p,1) − S(p,0) ≤ λ`。证明用 Savage–Dawid 表示定理把 `∂S/∂p` 写成权重函数 `ω(p) ≥ 0`。
- **Corollary（tex L1530–1554）**：若 `S(p,1) − S(p,0)` 有界，则存在有限 `λ` 同时满足两个激励；若该差无界，则对任意有限 `λ` 可能存在 `W(p_y) < W(p_{y'})`。

### Brier 与 log 的代入

- Brier：`S(p,1) = (1−p)²`，`S(p,0) = p²`，差 `= 1 − 2p ≤ 1`，所以取 `λ = 1` 满足条件；`R_RLCR` 即 `λ=1` 的 Brier 特例。
- Log：`S(p,1) = −log p`，`S(p,0) = −log(1−p)`，差 `= log((1−p)/p) → ∞ (p→0)`，任意有限 `λ` 无界。
- 主文 tex L449–452 说「任何满足 `S(p,1) − S(p,0) < λ` 的有界 proper scoring rule 有类似版本」，与 Lemma 2 的 `≤ λ` 及「bounded」表述略有出入；严格陈述以 Lemma 2 / Corollary 为准。

### 证明中的注意点（本 wiki 审读记录）

1. Lemma 2 证明的中间一行把 `W'(p)` 收尾写成 `= S(p,1) − S(p,0)`，漏掉了 `λ`；上一行 `λ − S(p,1) + S(p,0)` 才是正确形式，结论「`W` 非降 iff `S(p,1)−S(p,0) ≤ λ`」不受影响。
2. 证明使用了可微与 Savage–Dawid 表示，论文未显式列出 `S` 的正则性条件；对一般严格的 proper scoring rule 需要补足条件（见 [gaps-and-hypotheses.md](gaps-and-hypotheses.md) 空白登记 G4）。
3. 模型是非平稳学习过程（参数 `θ` 更新），Theorem 1 是给定 `y` 和固定分布的**静态**结论，不涉及 GRPO 组内标准化、KL、采样方差等训练动力学。

## 4. 数值原型校验

`scripts/wiki/rlcr/prototype_numbers.py`（结果写入 `docs/wiki/rlcr/data/prototype-results.json`）验证了：

- `reward_code = 1 + ½·Eq8` 在全部 101×2 个网格点上成立（最大误差 `1.1e-16`）。
- 校准置信度下的 Brier 期望奖励：`E_brier(p) = p²`，在 `p∈[0,1]` 严格递增（0.01 网格上最小增量 `1e-4`，对应 `p=0→0.01`）。
- 校准置信度下的 log 期望奖励 `E_log(p) = p(1+log p) + (1−p) log(1−p)` 的导数 `log(p/(1−p)) + 1` 在 `p = 1/(e+1) ≈ 0.26894` 为零；`p` 低于该点时 `E_log` 递减（例如 `p=0.2` 时 −0.3004，`p=0.3` 时 −0.3109，见 `brier_vs_log_at_p`）。这解释了 log-loss 下的退化解（见 [log-vs-brier-and-toy.md](log-vs-brier-and-toy.md)）。

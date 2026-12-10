import Mathlib
import Frontier.Core
import Frontier.Rlcr

/-!
# 把偏差-方差放到 GRPO advantage 上：rubric-rlcr 能赢的那一半

GRPO（本项目 `norm_adv_by_std_in_grpo: false`）的 advantage 是组内中心化奖励：

    A_i = R_i - (1/G) Σ_j R_j

对一个题目 `x`，`R_i` 由正确性 `c_i`、格式 `f_i`、置信度 `q_i` 决定。
把置信度机制当作随机源，把其余部分（正确性、格式）当作共享项。
-/

noncomputable section

namespace Frontier

/-- 单条 rollout 的代码形式奖励（格式有效时），见 `RewardFormula.compose`：
    `0.5 + 0.5 c + 0.5 (1 - (c - q)^2)`。 -/
def rewardCode (c q : ℝ) : ℝ := 0.5 + 0.5 * c + 0.5 * (1 - (c - q) ^ 2)

/-- 置信度机制给奖励带来的**额外方差**。
    固定 `c`，把 `q` 看作均值 `m`、方差 `v` 的随机变量，
    用二阶 Taylor（`(c-q)^2` 对 `q` 是二次，所以二阶展开是精确的）。 -/
def rewardVariance (c m v : ℝ) : ℝ := 0.25 * (4 * (c - m) ^ 2 * v + 2 * v ^ 2)

/-- 引理：`(c-q)^2` 对 `q` 的二阶展开精确成立。
    `q = m + δ` 时，`(c-q)^2 = (c-m)^2 - 2(c-m)δ + δ^2`。 -/
theorem brier_taylor (c m δ : ℝ) :
    (c - (m + δ)) ^ 2 = (c - m) ^ 2 - 2 * (c - m) * δ + δ ^ 2 := by
  ring

/-- `rewardVariance` 的定义展开。
    四阶矩假设下的概率解释见 `../rlcr-frontier.tex`；
    本定理本身只是定义等式，不断言任意分布都有高斯四阶矩。 -/
theorem reward_variance_formula (c m v : ℝ) :
    rewardVariance c m v = 0.25 * (4 * (c - m) ^ 2 * v + 2 * v ^ 2) := rfl

/-- 主定理 G（方差序）：在 `rewardVariance` 定义下，同一 `c`、同一平均置信度 `m`
    且置信度条件方差更小时，奖励方差表达式严格更小。 -/
theorem variance_order (c m v v' : ℝ) (hv : 0 ≤ v) (_hv' : 0 ≤ v')
    (h : v < v') : rewardVariance c m v < rewardVariance c m v' := by
  unfold rewardVariance
  nlinarith [sq_nonneg (c - m), mul_nonneg hv hv, sq_nonneg v']

/-- 主定理 H（零方差下界）：若某机制置信度恒定（`v = 0`），奖励方差为 0。
    这是 Brier 奖励能达到的最小方差。 -/
theorem zero_confidence_variance (c m : ℝ) : rewardVariance c m 0 = 0 := by
  unfold rewardVariance
  ring

/-- 主定理 I（代价）：零方差机制的期望奖励偏离最优。
    `q ≡ m` 时，期望 Brier 项是 `(c-m)^2` 的期望；除非 `m` 恰好等于
    逐点真实概率 `p`，否则期望奖励严格低于 RLCR 的理想极限。
    也就是说：**方差能降到 0，代价是期望奖励（偏差）变差。** -/
theorem zero_variance_cost (p m : ℝ) (hne : m ≠ p) :
    rlcrIdealRisk p < risk p m 0 := by
  have hpos : 0 < (p - m) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr (Ne.symm hne))
  have hid : rlcrIdealRisk p = noise p := rlcr_ideal_eq_noise p
  unfold risk
  rw [hid]
  nlinarith

/-- 主定理 J（前沿方向总结）。
    记 `B = E[(p-m)^2]`（平方偏差）、`V = E[v]`（置信度方差）、`N = E[p(1-p)]`。
    * RLCR 理想点在 `(0, N)`；
    * 任何机制的 Brier 风险 = `B + V + N ≥ N`；
    * 所以 rubric-rlcr 的点永远在 RLCR 理想点的**右上或重合**，不可能在左上。
    左上唯一可能的情形是把纵轴换成「梯度/advantage 方差」而非 Brier 风险，
    并且横轴换成「正确性偏差」而非校准偏差。 -/
theorem frontier_direction (p m v : ℝ) (hv : 0 ≤ v) :
    risk p m v ≥ rlcrIdealRisk p := no_mechanism_beats_rlcr_ideal p m v hv

end Frontier

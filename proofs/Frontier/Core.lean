import Mathlib

/-!
# rubric-rlcr 相对 RLCR 的偏差-方差帕累托比较

## 模型

一次 rollout 产生解答 `y`。正确性指示变量 `c ∈ {0,1}` 在 `y` 给定时的条件分布是
`Bernoulli (p y)`，`p y = Pr[c = 1 | y]`（沿用 RLCR 论文 Theorem 1 的记号）。

一个置信度机制 `A` 给出置信度 `q`。`q` 只依赖它所读到的信息，
所以它在给定 `y` 时有自己的条件分布。记

* `m y = E[q | y]`：平均置信度；
* `v y = Var[q | y]`：置信度的条件方差。

按上面的定义把 `(q - c) ^ 2` 对 `c` 求条件期望：

    E[(q - c)^2 | q, y] = p y * (1 - q)^2 + (1 - p y) * q^2
                        = (q - p y)^2 + p y * (1 - p y)

再对 `q` 求条件期望，得到**总偏差-方差恒等式**：

    Brier(A) = E[(p y - m y)^2] + E[v y] + E[p y * (1 - p y)]

三项分别是：平均置信度的平方偏差、置信度的条件方差、求解噪声底。
-/

noncomputable section

namespace Frontier

/-- `p` 是 `y` 给定时正确性的条件概率，因此在 `[0,1]` 内。 -/
structure Setup where
  /-- 每个解答 `y` 的成功概率。 -/
  p : ℝ
  /-- 置信度机制 A 在 `y` 给定时的平均置信度。 -/
  m : ℝ
  /-- 置信度机制 A 在 `y` 给定时的置信度方差。 -/
  v : ℝ
  /-- 置信度机制 B 的平均置信度。 -/
  m' : ℝ
  /-- 置信度机制 B 的置信度方差。 -/
  v' : ℝ
  hp : p ∈ Set.Icc (0 : ℝ) 1
  hm : m ∈ Set.Icc (0 : ℝ) 1
  hm' : m' ∈ Set.Icc (0 : ℝ) 1
  hv : 0 ≤ v
  hv' : 0 ≤ v'

/-- 置信度取值 `q` 给定时，对 `c ~ Bernoulli p` 的条件期望 Brier 损失。 -/
def condBrier (p q : ℝ) : ℝ := p * (1 - q) ^ 2 + (1 - p) * q ^ 2

/-- 求解噪声底：`p(1-p)`。 -/
def noise (p : ℝ) : ℝ := p * (1 - p)

/-- 置信度机制的 Brier 风险（单点版本）。 -/
def risk (p m v : ℝ) : ℝ := (p - m) ^ 2 + v + noise p

/-- 偏差分量：平均置信度相对 `p` 的平方偏差。 -/
def bias (p m : ℝ) : ℝ := (p - m) ^ 2

end Frontier

namespace Frontier

/-- 引理 1（逐点分解）：Brier 风险 = 平均置信度的平方偏差 + 置信度方差 + 求解噪声底。
    这就是 Brier 分解，写成偏差-方差形式。 -/
theorem risk_decomposition (p m v : ℝ) :
    risk p m v = bias p m + v + noise p := by
  unfold risk bias noise
  ring

/-- 引理 2（条件期望公式）：`E[(q-c)^2 | q,y] = (q - p)^2 + p(1-p)`。 -/
theorem condBrier_eq (p q : ℝ) :
    condBrier p q = (q - p) ^ 2 + noise p := by
  unfold condBrier noise
  ring

/-- 引理 3：置信度越偏离真实概率，Brier 风险越高（严格 proper）。 -/
theorem brier_strictly_proper {p q : ℝ} (_hp : p ∈ Set.Icc (0 : ℝ) 1)
    (_hq : q ∈ Set.Icc (0 : ℝ) 1) (hne : q ≠ p) :
    condBrier p p < condBrier p q := by
  rw [condBrier_eq, condBrier_eq]
  have : 0 < (q - p) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  nlinarith

/-- 引理 4：噪声底 `p(1-p)` 在 `[0,1]` 上非负，且上界为 `1/4`。 -/
theorem noise_bounds {p : ℝ} (hp : p ∈ Set.Icc (0 : ℝ) 1) :
    0 ≤ noise p ∧ noise p ≤ 1 / 4 := by
  obtain ⟨h0, h1⟩ := hp
  unfold noise
  constructor
  · exact mul_nonneg h0 (by linarith)
  · nlinarith [sq_nonneg (p - 1 / 2)]

/-- 主定理 A（帕累托支配的充分条件）。
    两个机制 `A`、`B` 作用在**同一批**解答上，因此噪声底相同、可以消去。
    只要 A 的平方偏差逐项不大于 B、条件方差逐项不大于 B，
    A 就在偏差-方差平面上支配 B。 -/
theorem pareto_dominates (p m m' v v' : ℝ)
    (hb : bias p m ≤ bias p m') (hv : v ≤ v') :
    risk p m v ≤ risk p m' v' := by
  unfold risk
  unfold bias at hb
  linarith

/-- 主定理 B（严格支配的两种情形）。 -/
theorem pareto_strict_of_bias (p m m' v v' : ℝ)
    (hb : bias p m < bias p m') (hv : v ≤ v') :
    risk p m v < risk p m' v' := by
  unfold risk
  unfold bias at hb
  nlinarith

theorem pareto_strict_of_variance (p m m' v v' : ℝ)
    (hb : bias p m ≤ bias p m') (hv : v < v') :
    risk p m v < risk p m' v' := by
  unfold risk
  unfold bias at hb
  nlinarith

/-- 主定理 C（反例：只有信息结构改进不够）。
    设两个机制的平均置信度相同、都等于 `p`，即都零偏差。
    若 A 的置信度方差更大，则 A 的 Brier 风险严格更高。
    因此「置信度来自更多信息」本身推不出帕累托支配。 -/
theorem information_alone_is_not_enough (p v v' : ℝ) (hv : v' < v) :
    risk p p v' < risk p p v := by
  unfold risk
  nlinarith

/-- 主定理 D（反例：额外信息改进平方偏差、却抬高 Brier 风险）。
    取 `p = 1/2`，`m = 1`（B 偏差 1/4），`m' = 1/2`（A 零偏差）。
    只要 A 的置信度方差超过 B 的 1/4 以上，A 的风险反而更高。 -/
theorem bias_gain_can_be_cancelled :
    risk (1/2) (1/2) (3/8) > risk (1/2) 1 0 := by
  unfold risk noise
  norm_num

/-- 主定理 E（把奖励换算回 Brier：代码形式与正文形式只差正仿射）。
    ADR-0002：`R_code = 1 + ½ R_eq8`，组内中心化后 advantage 只差 `½` 倍率。
    因此任何对 Brier 风险成立的结论，对两个奖励形式的期望排序同样成立。 -/
theorem reward_affine (c : ℝ) (q : ℝ) :
    (0.5 : ℝ) + 0.5 * c + 0.5 * (1 - (c - q) ^ 2)
      = 1 + 0.5 * (c - (q - c) ^ 2) := by
  ring

/-- 主定理 F（奖励形式不改变帕累托排序）。
    若 `risk A ≤ risk B`，则正文 Eq.8 与代码形式的期望奖励都保持同一方向。 -/
theorem reward_order_preserved (p m m' v v' : ℝ)
    (h : risk p m v ≤ risk p m' v') :
    p - risk p m' v' ≤ p - risk p m v := by
  linarith

end Frontier

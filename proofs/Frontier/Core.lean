import Mathlib

/-!
# 风险坐标的代数定义与帕累托比较

本模块形式化的是实数代数，不形式化测度、随机变量或期望。
`risk` 直接定义为平方校准偏差、置信度条件方差与正确性噪声底之和。
因此 `risk_decomposition` 只是定义展开，不是对 Brier 分解的概率证明。

概率解释见 `../rlcr-frontier.tex`。给定解答 `y`，记
`p = Pr[c = 1 | y]`、`m = E[q | y]`、`v = Var[q | y]`。
若 `Cov(q,c | y) = 0`，则直接展开二次矩可得

    E[(q-c)^2 | y] = (p-m)^2 + v + p(1-p)

这个概率结论及其不相关假设由 TeX 文稿说明，不由本模块的 `risk` 定义自动推出。
`condBrier` 是另一个固定 `q` 的 Bernoulli 矩代数表达式；把它解释为
`E[(q-c)^2 | q,y]` 还需要条件独立，主证明不采用这条较强的路径。
-/

noncomputable section

namespace Frontier

/-- 置信度固定为 `q` 时的 Bernoulli 期望损失表达式。
    这是一个代数定义，不主张任何条件独立性。 -/
def condBrier (p q : ℝ) : ℝ := p * (1 - q) ^ 2 + (1 - p) * q ^ 2

/-- 求解噪声底：`p(1-p)`。 -/
def noise (p : ℝ) : ℝ := p * (1 - p)

/-- 置信度机制的 Brier 风险（单点版本）。 -/
def risk (p m v : ℝ) : ℝ := (p - m) ^ 2 + v + noise p

/-- 偏差分量：平均置信度相对 `p` 的平方偏差。 -/
def bias (p m : ℝ) : ℝ := (p - m) ^ 2

end Frontier

namespace Frontier

/-- `risk` 的定义展开。Brier 风险的概率推导不在 Lean 中。 -/
theorem risk_decomposition (p m v : ℝ) :
    risk p m v = bias p m + v + noise p := by
  unfold risk bias noise
  ring

/-- 固定 `q` 时的 Bernoulli 期望损失满足二次恒等式。 -/
theorem condBrier_eq (p q : ℝ) :
    condBrier p q = (q - p) ^ 2 + noise p := by
  unfold condBrier noise
  ring

/-- 固定 `q` 时，`q = p` 是该 Bernoulli 期望损失的唯一极小点。 -/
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

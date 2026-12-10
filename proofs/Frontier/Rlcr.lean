import Mathlib
import Frontier.Core

/-!
# 固定正确率时的 RLCR 理想下界

本模块只比较同一个 `p` 下的代数风险坐标，不断言有限训练后的 RLCR 达到理想校准。

`rlcrIdealRisk p` 表示逐点 `m = p`、置信度条件方差为零的理想机制。
RLCR 论文 Theorem 1 的优化性质给出这一理想激励；本文件验证的是：任何具有相同 `p`
的风险坐标都不低于这个理想值，且等号要求 `m = p`、`v = 0`。

因此，在固定解答分布和上述概率解释下，不能证明另一机制严格优于 RLCR 的理想极限。
这不排除它优于有限训练后、校准不完美的实际 RLCR 工作点。
-/

noncomputable section

namespace Frontier

/-- RLCR 的理想极限：逐点 `q = p y`，条件方差为 0。 -/
def rlcrIdealRisk (p : ℝ) : ℝ := risk p p 0

/-- RLCR 的理想极限恰好是求解噪声底。 -/
theorem rlcr_ideal_eq_noise (p : ℝ) : rlcrIdealRisk p = noise p := by
  unfold rlcrIdealRisk risk noise
  ring

/-- 定理 1：没有任何置信度机制能低于 RLCR 的理想极限。
    平方偏差和方差都非负，所以 `risk p m v ≥ noise p`。 -/
theorem no_mechanism_beats_rlcr_ideal (p m v : ℝ) (hv : 0 ≤ v) :
    rlcrIdealRisk p ≤ risk p m v := by
  unfold rlcrIdealRisk risk noise
  nlinarith [sq_nonneg (p - m)]

/-- 定理 2：rubric-rlcr 若严格优于 RLCR 的理想极限，前提必然不成立。 -/
theorem rubric_strictly_better_is_contradiction (p m v : ℝ) (hv : 0 ≤ v)
    (h : risk p m v < rlcrIdealRisk p) : False := by
  have := no_mechanism_beats_rlcr_ideal p m v hv
  linarith

/-- 定理 3：rubric-rlcr 与 RLCR 打平当且仅当它自己也逐点完美。 -/
theorem rubric_ties_iff_perfect (p m v : ℝ) (hv : 0 ≤ v) :
    risk p m v = rlcrIdealRisk p ↔ m = p ∧ v = 0 := by
  constructor
  · intro h
    have hb : (p - m) ^ 2 = 0 := by
      by_contra hb
      have hbpos : 0 < (p - m) ^ 2 := lt_of_le_of_ne (sq_nonneg _) (Ne.symm hb)
      have : noise p < risk p m v := by
        unfold risk
        nlinarith
      rw [h, rlcr_ideal_eq_noise] at this
      exact lt_irrefl _ this
    refine ⟨?_, ?_⟩
    · have : p - m = 0 := by
        have h2 : (2 : ℕ) ≠ 0 := by norm_num
        exact (pow_eq_zero_iff h2).mp hb
      linarith
    · have hvv : v = 0 := by
        have hid : risk p m v = (p - m) ^ 2 + v + noise p := rfl
        rw [h, rlcr_ideal_eq_noise, hb] at hid
        linarith
      exact hvv
  · rintro ⟨hm, hv0⟩
    subst hm
    subst hv0
    unfold rlcrIdealRisk risk
    ring

end Frontier

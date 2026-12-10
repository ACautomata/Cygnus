import Mathlib
import Frontier.Core

/-!
# 为什么 RLCR 的机制不占帕累托优势

rubric-rlcr（ADR-0001）的打分段是纯推理：置信度 `q` 是同一个 `policy` 在解题段之后
再采样一次得到的，不进梯度，也不改变解答分布。

RLCR（论文 Eq.8）的置信度来自同一 rollout 的 `<confidence>` 标签，和解答同时进梯度。
它在同一批解答上能逐点把 `q` 推到 `p y`（Theorem 1, Lemma 1），把条件方差压到 0。
所以 RLCR 在理论上达到该解答分布下的 Brier 下界 `E[p(1-p)]`。

因此「rubric-rlcr 的偏差-方差前沿在 RLCR 左上」这个命题，**在置信度估计层面是假的**：
rubric-rlcr 最多与 RLCR 打平（自己的打分器也恰好逐点完美时），一般更差。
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

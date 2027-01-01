import Frontier.Layers.Protocol

/-! # Paper-shape Bayes act: the optimum is `q* = p` -/

namespace Frontier.Mechanism

/-- Expected reward of a format-valid attempt at true correctness probability `p` and
reported confidence `q`: the two-point weighted average over `c ∈ {0, 1}`. -/
def expectedReward (p q : ℚ) : ℚ :=
  p * rewardOf true 1 q + (1 - p) * rewardOf true 0 q

/-- Closed form of the expected reward. -/
theorem expectedReward_closed_form (p q : ℚ) :
    expectedReward p q = 1 / 2 + p / 2 + (1 - (p * (1 - q) ^ 2 + (1 - p) * q ^ 2)) / 2 := by
  simp only [expectedReward, rewardOf_true]
  ring

/-- The paper-shape expected reward is maximized at the true probability `q = p`. -/
theorem mech_bayes_act_paper_le (p q : ℚ) (_hp0 : 0 ≤ p) (_hp1 : p ≤ 1)
    (_hq0 : 0 ≤ q) (_hq1 : q ≤ 1) : expectedReward p q ≤ expectedReward p p := by
  have h : expectedReward p p - expectedReward p q = (q - p) ^ 2 / 2 := by
    simp only [expectedReward, rewardOf_true]
    ring
  linarith [sq_nonneg (q - p)]

end Frontier.Mechanism

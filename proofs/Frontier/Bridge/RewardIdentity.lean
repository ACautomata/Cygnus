import Frontier.Layers.Protocol

/-! # Reward bridge identities: `rewardOf` simplification and expectation as Brier risk.
No independence or moment assumptions; not a claim about the parser or training. -/

namespace Frontier

/-- On `c ∈ {0, 1}` the format-valid reward simplifies to `1 + c*q - q^2/2`. -/
theorem est_reward_simplify_of_valid (c q : ℚ) (hc : c = 0 ∨ c = 1) :
    1 / 2 + c / 2 + (1 - (c - q) ^ 2) / 2 = 1 + c * q - q ^ 2 / 2 := by
  rcases hc with rfl | rfl <;> ring

/-- For any finite law of correctness `C` and confidence `Q`, `E[R] = 1 + (E[C] - E[(Q - C)^2])/2`. -/
theorem est_reward_expectation_bridge {Ω : Type} [Fintype Ω] (P : FinProb Ω)
    (C Q : Ω → ℚ) :
    P.E (fun ω => 1 / 2 + C ω / 2 + (1 - (Q ω - C ω) ^ 2) / 2)
      = 1 + (P.E C - P.E (fun ω => (Q ω - C ω) ^ 2)) / 2 := by
  have hsplit : ∀ ω,
      P.w ω * (1 / 2 + C ω / 2 + (1 - (Q ω - C ω) ^ 2) / 2)
        = P.w ω / 2 + (P.w ω * C ω) / 2
          + (P.w ω - P.w ω * (Q ω - C ω) ^ 2) / 2 := by
    intro ω
    ring
  simp only [FinProb.E, hsplit, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.sum_div]
  rw [P.total]
  ring

end Frontier

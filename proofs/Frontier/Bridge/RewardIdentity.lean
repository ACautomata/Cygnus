import Frontier.Layers.Prob
import Frontier.Layers.Protocol

/-!
# E2: the reward bridge

`Layer: L2` for the pointwise simplification, `Layer: agnostic` for the expectation
identity.

The protocol reward of a format-valid attempt is a pure function of the correctness
indicator `c` and the confidence `q`. On the valid domain `c ∈ {0, 1}` it simplifies to
`1 + c*q - q^2/2`, and its expectation over *any* joint distribution of `(C, Q)` is
`1 + (E[C] - Brier)/2`, where the Brier term is `E[(Q - C)^2]`. No independence, no
moment assumptions, and no conditioning on the per-question accuracy are used.
-/

namespace Frontier

/-- `Layer: L2` (protocol-level algebra).

On the valid correctness domain `c ∈ {0, 1}`, the format-valid reward equals
`1 + c*q - q^2/2`. -/
theorem est_reward_simplify_of_valid (c q : ℚ) (hc : c = 0 ∨ c = 1) :
    1 / 2 + c / 2 + (1 - (c - q) ^ 2) / 2 = 1 + c * q - q ^ 2 / 2 := by
  rcases hc with rfl | rfl <;> ring

/-- `Layer: agnostic` (E2 bridge identity).

For an arbitrary joint distribution of correctness indicators `C` and confidences `Q`,
the expected format-valid reward is `1 + (E[C] - E[(Q - C)^2]) / 2`. The two expectations
are over any finite probability space; no independence or moment hypotheses are required.
-/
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

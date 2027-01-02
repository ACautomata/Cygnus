import Mathlib
import Frontier.Layers.Protocol

/-! # Information-state Brier identities: conditional risk decomposition on a finite law.
Finite `ℚ` algebra; does not model the parser, verifier or training dynamics. -/
open scoped BigOperators
namespace Frontier
variable {Ω κ : Type} [Fintype Ω] [Fintype κ] [DecidableEq κ]

/-- Conditional Brier risk splits into conditional variance and the squared gap to `E[C | Y]`. -/
theorem audit_cond_brier_risk_decomp (P : FinProb Ω) (Y : Ω → κ) (C : Ω → ℚ)
    (m : FinProb.CondMean P Y C) (q : κ → ℚ) :
    P.E (fun ω => (q (Y ω) - C ω) ^ 2)
      = P.E (fun ω => (q (Y ω) - m.c (Y ω)) ^ 2) + ∑ y, P.sliceVar Y C m y := by
  have hdev : ∀ y, ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * (C ω - m.c y) = 0 := by
    intro y
    have h : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * (C ω - m.c y))
        = P.sliceSum Y C y - P.mass Y y * m.c y := by
      rw [FinProb.sliceSum, FinProb.mass, Finset.sum_mul, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun ω _ => by ring
    rw [h, m.spec y, sub_self]
  have hcross : P.E (fun ω => 2 * ((q (Y ω) - m.c (Y ω)) * (m.c (Y ω) - C ω))) = 0 := by
    rw [FinProb.E, ← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
      (fun ω => P.w ω * (2 * ((q (Y ω) - m.c (Y ω)) * (m.c (Y ω) - C ω))))]
    refine Finset.sum_eq_zero fun y _ => ?_
    have hinner : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
          P.w ω * (2 * ((q (Y ω) - m.c (Y ω)) * (m.c (Y ω) - C ω))))
        = -2 * (q y - m.c y) * ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
            P.w ω * (C ω - m.c y) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun ω hω => by rw [(Finset.mem_filter.mp hω).2]; ring
    rw [hinner, hdev y, mul_zero]
  have hcosq : P.E (fun ω => (C ω - m.c (Y ω)) ^ 2) = ∑ y, P.sliceVar Y C m y := by
    rw [FinProb.E, ← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
      (fun ω => P.w ω * (C ω - m.c (Y ω)) ^ 2)]
    exact Finset.sum_congr rfl fun y _ => by
      rw [FinProb.sliceVar]
      exact Finset.sum_congr rfl fun ω hω => by rw [(Finset.mem_filter.mp hω).2]
  have h3 : ∀ a b c : Ω → ℚ, P.E (fun ω => a ω + b ω + c ω) = P.E a + P.E b + P.E c := by
    intro a b c
    simp only [FinProb.E, mul_add, Finset.sum_add_distrib]
  rw [show (fun ω => (q (Y ω) - C ω) ^ 2) = fun ω => (q (Y ω) - m.c (Y ω)) ^ 2
      + 2 * ((q (Y ω) - m.c (Y ω)) * (m.c (Y ω) - C ω)) + (C ω - m.c (Y ω)) ^ 2 from
    funext fun ω => by ring]
  rw [h3, hcross, add_zero, hcosq]
/-- Format-valid paper reward equals `1 + E[(E[C | Y])^2]/2 - E[(q(Y) - E[C | Y])^2]/2`. -/
theorem audit_paper_reward_cond_decomp (P : FinProb Ω) (Y : Ω → κ) (C : Ω → ℚ)
    (m : FinProb.CondMean P Y C) (q : κ → ℚ) (hbin : ∀ ω, C ω = 0 ∨ C ω = 1) :
    P.E (fun ω => rewardOf true (C ω) (q (Y ω)))
      = P.E (fun ω => 1 + (m.c (Y ω)) ^ 2 / 2)
        - P.E (fun ω => (q (Y ω) - m.c (Y ω)) ^ 2) / 2 := by
  have hbridge : P.E (fun ω => rewardOf true (C ω) (q (Y ω)))
      = P.E (fun ω => 1 + C ω * q (Y ω) - (q (Y ω)) ^ 2 / 2) := by
    rw [FinProb.E, FinProb.E]
    refine Finset.sum_congr rfl fun ω _ => ?_
    rw [rewardOf_true]
    rcases hbin ω with h | h <;> rw [h] <;> ring
  have hexp : P.E (fun ω => C ω * q (Y ω)) = P.E (fun ω => m.c (Y ω) * q (Y ω)) := by
    rw [FinProb.E, FinProb.E, ← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
      (fun ω => P.w ω * (C ω * q (Y ω))), ← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
      (fun ω => P.w ω * (m.c (Y ω) * q (Y ω)))]
    refine Finset.sum_congr rfl fun y _ => ?_
    have hleft : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * (C ω * q (Y ω)))
        = P.sliceSum Y C y * q y := by
      rw [FinProb.sliceSum, Finset.sum_mul]
      exact Finset.sum_congr rfl fun ω hω => by rw [(Finset.mem_filter.mp hω).2]; ring
    have hright : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
          P.w ω * (m.c (Y ω) * q (Y ω))) = P.mass Y y * (m.c y * q y) := by
      rw [FinProb.mass, Finset.sum_mul]
      exact Finset.sum_congr rfl fun ω hω => by rw [(Finset.mem_filter.mp hω).2]
    rw [hleft, hright, ← mul_assoc, m.spec y]
  have hadd : ∀ a b : Ω → ℚ, P.E (fun ω => a ω + b ω) = P.E a + P.E b := by
    intro a b
    simp only [FinProb.E, mul_add, Finset.sum_add_distrib]
  have hsplit : P.E (fun ω => 1 + C ω * q (Y ω) - (q (Y ω)) ^ 2 / 2)
      = P.E (fun ω => 1 + m.c (Y ω) * q (Y ω) - (q (Y ω)) ^ 2 / 2) := by
    rw [show (fun ω => 1 + C ω * q (Y ω) - (q (Y ω)) ^ 2 / 2)
        = fun ω => (1 - (q (Y ω)) ^ 2 / 2) + C ω * q (Y ω) from funext fun ω => by ring,
      show (fun ω => 1 + m.c (Y ω) * q (Y ω) - (q (Y ω)) ^ 2 / 2)
        = fun ω => (1 - (q (Y ω)) ^ 2 / 2) + m.c (Y ω) * q (Y ω) from funext fun ω => by ring,
      hadd, hadd, hexp]
  have hgoal : P.E (fun ω => 1 + m.c (Y ω) * q (Y ω) - (q (Y ω)) ^ 2 / 2)
      = P.E (fun ω => 1 + (m.c (Y ω)) ^ 2 / 2)
        - P.E (fun ω => (q (Y ω) - m.c (Y ω)) ^ 2) / 2 := by
    rw [FinProb.E, FinProb.E, FinProb.E, Finset.sum_div, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun ω _ => by ring
  rw [hbridge, hsplit, hgoal]

end Frontier

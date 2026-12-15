import Frontier.Layers.Prob

/-!
# Layer tags and the minimal cross-layer non-implication

`Layer: agnostic.`

The three layers of the rubric-RLCR analysis are three *conditioning variables*, not
effect types: L1 is the question `x`, L2 is the solve segment `y` (the solve text without
the confidence label), L3 is the group.

Three symbols carry the layers:

* `L1Rate P C = E_P[C]` is the L1 (per-question) rate functional;
* `FinProb.IsDetGiven` (in `Frontier.Layers.Prob`) is the L2 determinacy symbol;
* `GroupIndex K = Fin K` is the L3 group index.

No theorem of this package uses the L1 per-question accuracy `p` as a hypothesis.

This file also records the minimal evidence that L2-side information does not determine
L1 quantities: two joint distributions that agree that `C` is a deterministic function of
`Y = id`, yet assign different expectations to `C`.
-/

namespace Frontier

/-- `Layer: L1`.

The L1 (per-question) rate functional: the expectation of a `0/1`-valued correctness
indicator under the finite law `P`. This is the only L1 symbol of the package; no theorem
uses it as a hypothesis. -/
def L1Rate {Ω : Type} [Fintype Ω] (P : FinProb Ω) (C : Ω → ℚ) : ℚ := P.E C

/-- `Layer: L3`.

The group index: the `K` rollouts that share one question. This is the L3 group symbol,
used as the index type of the baseline theorems in `Frontier/Estimator/Baseline.lean`. -/
abbrev GroupIndex (K : ℕ) := Fin K

/-- `Layer: agnostic` (cross-layer counterexample).

Two finite probability spaces on `Fin 2` on which the correct-answer indicator `C` is a
deterministic function of `Y = id`, but whose expectations of `C` differ (`1/2` versus `1`).
Hence conditioning at L2 does not determine an L1 average. Witness masses: `[1/2, 1/2]`
and `[1, 0]` with `C = [1, 0]`. -/
theorem est_l2_not_determine_l1_witness :
    ∃ (P₁ P₂ : FinProb (Fin 2)) (C : Fin 2 → ℚ),
      (∀ y, C y = 0 ∨ C y = 1) ∧
      P₁.IsDetGiven id C ∧ P₂.IsDetGiven id C ∧
      L1Rate P₁ C ≠ L1Rate P₂ C := by
  let P₁ : FinProb (Fin 2) :=
    { w := ![1 / 2, 1 / 2]
      nonneg := by
        intro i
        fin_cases i <;> norm_num
      total := by
        simp [Fin.sum_univ_two]
        norm_num }
  let P₂ : FinProb (Fin 2) :=
    { w := ![1, 0]
      nonneg := by
        intro i
        fin_cases i <;> norm_num
      total := by
        simp [Fin.sum_univ_two] }
  let C : Fin 2 → ℚ := ![1, 0]
  have hbin : ∀ y, C y = 0 ∨ C y = 1 := by
    intro y
    fin_cases y <;> simp [C]
  have hdet₁ : P₁.IsDetGiven id C := by
    intro ω ω' h
    rw [show ω = ω' from h]
  have hdet₂ : P₂.IsDetGiven id C := by
    intro ω ω' h
    rw [show ω = ω' from h]
  have hne : L1Rate P₁ C ≠ L1Rate P₂ C := by
    have e₁ : L1Rate P₁ C = 1 / 2 := by
      simp [L1Rate, FinProb.E, P₁, C, Fin.sum_univ_two]
    have e₂ : L1Rate P₂ C = 1 := by
      simp [L1Rate, FinProb.E, P₂, C, Fin.sum_univ_two]
    rw [e₁, e₂]
    norm_num
  exact ⟨P₁, P₂, C, hbin, hdet₁, hdet₂, hne⟩

end Frontier

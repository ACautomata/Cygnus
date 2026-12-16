import Frontier.Audit.InformationState

/-!
# T2: joint-policy bridges and the information-state boundary

`Layer: L2` (conditioning on the reporting state `Y`). The reporting confidence
is `Y`-measurable. The variance bridge never substitutes an unqualified coarse
rate for the reporting-state rate: it is exactly the variance of the latter.

For the deterministic verifier, correctness is a `0/1` function of `Y`, so
`c_det² = c_det`. Comparing two complete joint policies on the same finite
outcome space, a greater Bayes value therefore implies greater correctness.
Under stochastic latent correctness the Bayes value is `E[p_cond²]`, not
`E[p_cond]`; the kernel-checked finite grid provides a strict inversion.
-/

open scoped BigOperators

namespace Frontier

variable {Ω κ : Type} [Fintype Ω] [Fintype κ] [DecidableEq κ]

/-- `Layer: L2` (expectation of a finite conditional mean). -/
theorem audit_expectation_fine_conditional_mean
    (P : FinProb Ω) (Y : Ω → κ) (C : Ω → ℚ)
    (m : FinProb.CondMean P Y C) :
    P.E C = P.E (fun ω => m.c (Y ω)) := by
  simp only [FinProb.E]
  rw [← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y (fun ω => P.w ω * C ω)]
  rw [← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y (fun ω => P.w ω * m.c (Y ω))]
  apply Finset.sum_congr rfl
  intro y _
  have hleft : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * C ω)
      = P.sliceSum Y C y := rfl
  have hright : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * m.c (Y ω))
      = P.mass Y y * m.c y := by
    rw [FinProb.mass, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro ω hω
    rw [(Finset.mem_filter.mp hω).2]
  rw [hleft, hright, m.spec]

/-- `Layer: L2` (joint Bayes second-moment bridge).

The second moment is the between-reporting-state variance plus squared marginal
accuracy, not the variance alone. -/
theorem audit_joint_bayes_second_moment_eq_variance_add_accuracy_sq
    (P : FinProb Ω) (Y : Ω → κ) (C : Ω → ℚ)
    (m : FinProb.CondMean P Y C) :
    P.E (fun ω => m.c (Y ω) ^ 2) =
      P.Var (fun ω => m.c (Y ω)) + (P.E C) ^ 2 := by
  have hmean : P.E (fun ω => m.c (Y ω)) = P.E C :=
    (audit_expectation_fine_conditional_mean P Y C m).symm
  have hvar : P.Var (fun ω => m.c (Y ω)) =
      P.E (fun ω => m.c (Y ω) ^ 2) - (P.E C) ^ 2 := by
    rw [FinProb.var_eq, hmean]
  calc
    P.E (fun ω => m.c (Y ω) ^ 2)
        = (P.E (fun ω => m.c (Y ω) ^ 2) - (P.E C) ^ 2) + (P.E C) ^ 2 := by ring
    _ = P.Var (fun ω => m.c (Y ω)) + (P.E C) ^ 2 := by rw [← hvar]

/-- `Layer: L2` (Bayes second moment minus marginal accuracy).

The subtraction of accuracy contributes the marginal Bernoulli variance term;
omitting it would falsely equate the left side with between-state variance. -/
theorem audit_joint_bayes_gap_eq_variance_sub_marginal_bernoulli_variance
    (P : FinProb Ω) (Y : Ω → κ) (C : Ω → ℚ)
    (m : FinProb.CondMean P Y C) :
    P.E (fun ω => m.c (Y ω) ^ 2) - P.E C =
      P.Var (fun ω => m.c (Y ω)) - P.E C * (1 - P.E C) := by
  rw [audit_joint_bayes_second_moment_eq_variance_add_accuracy_sq P Y C m]
  ring


/-- `Layer: L2` (deterministic verifier Bayes value).

The conditional mean is explicitly `c_det`; zero-mass slices cannot silently
carry an invented latent probability. -/
theorem audit_deterministic_bayes_value_eq_accuracy
    (P : FinProb Ω) (Y : Ω → κ) (c_det : κ → ℚ)
    (m : FinProb.CondMean P Y (fun ω => c_det (Y ω)))
    (hm : ∀ y, m.c y = c_det y)
    (hb : ∀ y, c_det y = 0 ∨ c_det y = 1) :
    P.E (fun ω => m.c (Y ω) ^ 2) = P.E (fun ω => c_det (Y ω)) := by
  apply FinProb.E_congr
  intro ω
  rw [hm]
  rcases hb (Y ω) with h | h <;> rw [h] <;> norm_num

/-- `Layer: L2` (deterministic verifier positive joint-policy bridge).

Two candidate joint policies may have different deterministic correctness laws
on the same finite outcome space. If the first has the greater reporting-state
Bayes value, it also has the greater expected correctness. The confidence gap
is absent because both candidates use their respective conditional optima. -/
theorem audit_deterministic_joint_optimum_preserves_accuracy
    (P : FinProb Ω) (Y : Ω → κ) (c_det d_det : κ → ℚ)
    (m : FinProb.CondMean P Y (fun ω => c_det (Y ω)))
    (n : FinProb.CondMean P Y (fun ω => d_det (Y ω)))
    (hm : ∀ y, m.c y = c_det y) (hn : ∀ y, n.c y = d_det y)
    (hb : ∀ y, c_det y = 0 ∨ c_det y = 1)
    (hd : ∀ y, d_det y = 0 ∨ d_det y = 1)
    (hvalue : P.E (fun ω => m.c (Y ω) ^ 2) ≥
      P.E (fun ω => n.c (Y ω) ^ 2)) :
    P.E (fun ω => c_det (Y ω)) ≥ P.E (fun ω => d_det (Y ω)) := by
  rw [← audit_deterministic_bayes_value_eq_accuracy P Y c_det m hm hb]
  rw [← audit_deterministic_bayes_value_eq_accuracy P Y d_det n hn hd]
  exact hvalue

end Frontier

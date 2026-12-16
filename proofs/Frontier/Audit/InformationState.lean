import Frontier.Layers.Prob
import Frontier.Layers.Protocol
import Frontier.Estimator.Variance

/-!
# T1: Information-state identities and minimal witnesses

`Layer: L2` (conditioning on the reporting information state `𝓕`).

Let `Y : Ω → κ` represent the information state available when confidence is
reported (for the solve-segment state `𝓕 = σ(solve_segment)`, `Y` is the solve
segment), `C : Ω → ℚ` the latent correctness indicator, and `Q : Ω → ℚ` the
reported confidence.

* `audit_cond_brier_risk_decomp` is the core conditional Brier identity:
  when `Q = q ∘ Y` is `𝓕`-measurable,
  `E[(Q - C)²] = E[(Q - E[C | Y])²] + ∑_y Var(C | Y = y)`.
  For a deterministic verifier `C = c_det ∘ Y`, the conditional variance term is
  zero and `E[C | Y] = c_det(Y) ∈ {0, 1}`; for stochastic latent correctness,
  `E[C | Y] = p_cond(Y)` and `Var(C | Y = y) = p_cond(y) * (1 - p_cond(y))`.
  The two symbols are never identified by an unqualified `p`.
* `audit_det_verifier_cond_brier_zero` shows that reporting the deterministic
  verifier outcome achieves zero conditional Brier risk on every slice.
* `audit_paper_reward_cond_decomp` links the format-valid paper-code reward to
  the excess conditional Brier risk on `{0, 1}`-valued correctness:
  `E[R] = 1 + E[p_cond²] / 2 - ½ E[(Q - p_cond)²]`.
* `audit_marginal_not_conditional_counterexample` refutes the cross-layer
  proposition that matching the marginal correctness rate with a constant
  confidence implies conditional calibration.
-/

open scoped BigOperators

namespace Frontier

variable {Ω κ : Type} [Fintype Ω] [Fintype κ] [DecidableEq κ]

/-- `Layer: L2` (conditional Brier risk decomposition).

If the reported confidence is `𝓕`-measurable (`Q ω = q (Y ω)`), the total Brier
risk decomposes into the excess risk of `q` around the slice mean `E[C | Y]`
plus the irreducible within-slice variance of `C`. No independence assumption
between `Q` and `C` is needed beyond measurability of `Q` with respect to `Y`. -/
theorem audit_cond_brier_risk_decomp (P : FinProb Ω) (Y : Ω → κ) (C : Ω → ℚ)
    (m : FinProb.CondMean P Y C) (q : κ → ℚ) :
    P.E (fun ω => (q (Y ω) - C ω) ^ 2)
      = P.E (fun ω => (q (Y ω) - m.c (Y ω)) ^ 2)
        + ∑ y, P.sliceVar Y C m y := by
  have hpt : ∀ ω, (q (Y ω) - C ω) ^ 2
      = (q (Y ω) - m.c (Y ω)) ^ 2
        + 2 * ((q (Y ω) - m.c (Y ω)) * (m.c (Y ω) - C ω))
        + (C ω - m.c (Y ω)) ^ 2 := by
    intro ω
    ring
  simp only [hpt]
  rw [FinProb.E_add3, FinProb.E_mul_left]
  have hcross : P.E (fun ω => (q (Y ω) - m.c (Y ω)) * (m.c (Y ω) - C ω)) = 0 := by
    rw [FinProb.E]
    rw [← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
      (fun ω => P.w ω * ((q (Y ω) - m.c (Y ω)) * (m.c (Y ω) - C ω)))]
    refine Finset.sum_eq_zero (fun y _ => ?_)
    have hinner :
        (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
            P.w ω * ((q (Y ω) - m.c (Y ω)) * (m.c (Y ω) - C ω)))
          = (q y - m.c y) * (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
              P.w ω * (m.c y - C ω)) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun ω hω => by
        rw [(Finset.mem_filter.mp hω).2]
        ring)
    rw [hinner]
    have hzero := est_slice_deviation_eq P Y C m y
    have hneg : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
        P.w ω * (m.c y - C ω))
        = -(∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
            P.w ω * (C ω - m.c y)) := by
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl (fun ω _ => by ring)
    rw [hneg, hzero, m.spec y, sub_self, neg_zero, mul_zero]
  rw [hcross, mul_zero, add_zero, est_E_cond_sq_eq_sum_sliceVar P Y C m]

omit [Fintype κ] in
/-- `Layer: L2` (deterministic verifier).

If correctness is a deterministic function `c_det` of the information state and
the reported confidence equals `c_det`, then the conditional Brier risk is zero
on every slice and the total Brier risk is zero. -/
theorem audit_det_verifier_cond_brier_zero (P : FinProb Ω) (Y : Ω → κ) (c_det : κ → ℚ)
    (m : FinProb.CondMean P Y (fun ω => c_det (Y ω))) :
    P.E (fun ω : Ω => (c_det (Y ω) - c_det (Y ω)) ^ 2) = 0
      ∧ ∀ y, P.sliceVar Y (fun ω => c_det (Y ω)) m y = 0 := by
  constructor
  · simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, P.E_const]
  · have hdet : P.IsDetGiven Y (fun ω => c_det (Y ω)) := by
      intro ω ω' h
      simp only
      rw [h]
    exact est_cond_var_zero_of_det P Y (fun ω => c_det (Y ω)) m hdet

/-- `Layer: L2` (paper-code expected reward bridge).

For a `0/1`-valued correctness indicator `C` and an `𝓕`-measurable confidence
`q ∘ Y`, the expected paper-code reward equals
`1 + E[(E[C | Y])²] / 2 - ½ E[(q(Y) - E[C | Y])²]`.
Here `E[C | Y]` is `c_det` under a deterministic verifier and `p_cond` under a
stochastic latent-correctness environment. -/
theorem audit_paper_reward_cond_decomp (P : FinProb Ω) (Y : Ω → κ) (C : Ω → ℚ)
    (m : FinProb.CondMean P Y C) (q : κ → ℚ)
    (hbin : ∀ ω, C ω = 0 ∨ C ω = 1) :
    P.E (fun ω => rewardOf true (C ω) (q (Y ω)))
      = P.E (fun ω => 1 + (m.c (Y ω)) ^ 2 / 2)
        - P.E (fun ω => (q (Y ω) - m.c (Y ω)) ^ 2) / 2 := by
  have hbridge : P.E (fun ω => rewardOf true (C ω) (q (Y ω)))
      = P.E (fun ω => 1 + C ω * q (Y ω) - (q (Y ω)) ^ 2 / 2) := by
    apply FinProb.E_congr
    intro ω
    rw [rewardOf_true]
    rcases hbin ω with h | h <;> rw [h] <;> ring
  have hexp : P.E (fun ω => C ω * q (Y ω))
      = P.E (fun ω => m.c (Y ω) * q (Y ω)) := by
    rw [FinProb.E, FinProb.E]
    rw [← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
      (fun ω => P.w ω * (C ω * q (Y ω)))]
    rw [← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
      (fun ω => P.w ω * (m.c (Y ω) * q (Y ω)))]
    refine Finset.sum_congr rfl (fun y _ => ?_)
    have hleft : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
        P.w ω * (C ω * q (Y ω)))
        = (P.sliceSum Y C y) * q y := by
      rw [FinProb.sliceSum, Finset.sum_mul]
      exact Finset.sum_congr rfl (fun ω hω => by
        rw [(Finset.mem_filter.mp hω).2]
        ring)
    have hright : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
        P.w ω * (m.c (Y ω) * q (Y ω)))
        = (P.mass Y y * m.c y) * q y := by
      rw [FinProb.mass, mul_assoc, Finset.sum_mul]
      exact Finset.sum_congr rfl (fun ω hω => by
        rw [(Finset.mem_filter.mp hω).2])
    rw [hleft, hright, m.spec y]
  rw [hbridge]
  have hsplit : P.E (fun ω => 1 + C ω * q (Y ω) - (q (Y ω)) ^ 2 / 2)
      = P.E (fun ω => 1 + m.c (Y ω) * q (Y ω) - (q (Y ω)) ^ 2 / 2) := by
    have hfun : (fun ω => 1 + C ω * q (Y ω) - (q (Y ω)) ^ 2 / 2)
        = fun ω => (1 - (q (Y ω)) ^ 2 / 2) + C ω * q (Y ω) := by
      funext ω
      ring
    have hfun' : (fun ω => 1 + m.c (Y ω) * q (Y ω) - (q (Y ω)) ^ 2 / 2)
        = fun ω => (1 - (q (Y ω)) ^ 2 / 2) + m.c (Y ω) * q (Y ω) := by
      funext ω
      ring
    rw [hfun, hfun', FinProb.E_add, FinProb.E_add, hexp]
  rw [hsplit]
  simp only [FinProb.E, Finset.sum_div, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro ω _
  ring

/-- `Layer: L2` (negative control: marginal rate equality does not imply conditional calibration).

Two equally likely solve segments have conditional Bernoulli rates `1/2` and `1/3`.
Reporting the constant confidence `1/2` yields total Brier risk `1/4`, strictly
above the conditional minimum `17/72`, and its excess conditional risk is
concentrated on the second solve segment. -/
theorem audit_marginal_not_conditional_counterexample :
    ∃ (P : FinProb (Fin 2 × Fin 2)) (Y : Fin 2 × Fin 2 → Fin 2) (C : Fin 2 × Fin 2 → ℚ)
      (m : FinProb.CondMean P Y C),
      Y = Prod.fst
      ∧ m.c 0 = 1 / 2 ∧ m.c 1 = 1 / 3
      ∧ P.E (fun _ => (1 / 2 : ℚ)) = 1 / 2
      ∧ P.E C = 5 / 12
      ∧ P.E (fun ω => ((1 / 2 : ℚ) - C ω) ^ 2) = 1 / 4
      ∧ P.E (fun ω => (m.c (Y ω) - C ω) ^ 2) = 17 / 72
      ∧ (17 / 72 : ℚ) < 1 / 4 := by
  let P : FinProb (Fin 2 × Fin 2) :=
    { w := fun ω => if ω.1 = 0 then (1 / 4 : ℚ) else if ω.2 = 0 then 1 / 6 else 1 / 3
      nonneg := by
        intro ω
        split_ifs <;> norm_num
      total := by
        rw [Fintype.sum_prod_type]
        simp [Fin.sum_univ_two]
        norm_num }
  let Y : Fin 2 × Fin 2 → Fin 2 := Prod.fst
  let C : Fin 2 × Fin 2 → ℚ := fun ω => if ω.2 = 0 then 1 else 0
  let m : FinProb.CondMean P Y C :=
    { c := fun y => if y = 0 then 1 / 2 else 1 / 3
      spec := by
        intro y
        fin_cases y <;>
          rw [FinProb.mass, FinProb.sliceSum, Finset.sum_filter, Finset.sum_filter,
            Fintype.sum_prod_type_right, Fintype.sum_prod_type_right] <;>
          simp [Y, C, P] <;>
          norm_num }
  have hmin : P.E (fun ω => (m.c (Y ω) - C ω) ^ 2) = 17 / 72 := by
    rw [FinProb.E, Fintype.sum_prod_type]
    norm_num [Fin.sum_univ_two, Y, C, m, P]
  have hmean : P.E C = 5 / 12 := by
    rw [FinProb.E, Fintype.sum_prod_type]
    norm_num [Fin.sum_univ_two, C, P]
  have hrisk : P.E (fun ω => ((1 / 2 : ℚ) - C ω) ^ 2) = 1 / 4 := by
    rw [FinProb.E, Fintype.sum_prod_type]
    norm_num [Fin.sum_univ_two, C, m, P]
  have hconst : P.E (fun _ => (1 / 2 : ℚ)) = 1 / 2 := P.E_const (1 / 2)
  exact ⟨P, Y, C, m, rfl, by simp [m], by simp [m], hconst, hmean, hrisk, hmin, by norm_num⟩

end Frontier

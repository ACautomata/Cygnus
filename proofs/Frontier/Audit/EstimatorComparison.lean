import Frontier.Estimator.Baseline
import Frontier.Estimator.Variance
import Frontier.Audit.InformationState

/-!
# T4: Frozen-rollout gradient estimators — bias, second moment, and SNR

`Layer: L3` (group layer), spliced with the L2 confidence-conditioning layer.

This module formalises only what ticket #129 adds on top of the already-proved
baseline and variance lemmas; it does **not** repackage them as new results.

* `audit_self_inclusive_scaling` and `audit_loo_unbiased` are thin aliases of
  `est_self_inclusive_baseline_scaling_at_piTheta` and
  `est_loo_baseline_unbiased_at_piTheta`, reused as lemmas.
* `audit_scale_compensated_bias` is new: replacing the self-inclusive mean by the
  naively rescaled baseline `(K/(K-1))·R̄` is **not** the bias correction of the
  self-inclusive estimator. Only the baseline is rescaled, so its expected
  first-order term is `g − g/(K-1) = ((K-2)/(K-1))·g`, not `g`.
  The kernel witness `Grid.grid_t4_scale_compensated_zero_signal` instantiates the
  exact `K = 2` policy of the Python audit where this yields a zero expected
  gradient while the true target is `5/16`.
* `audit_weighted_baseline_unbiased_iff` is new: for a normalised weighted
  baseline `b = Σ j, w j·X j / Σ j, w j` and the group-mean score `D̄`,
  `E[(X i − b)·D i] = g − E[b·D̄]`, so unbiasedness holds **iff** `E[b·D̄] = 0`.
  The LOO cross condition is a sufficient hypothesis, not an identity that any
  weighting inherits.
* `audit_rao_blackwell_variance_drop` is new: exact confidence expectation
  (conditioning on the solve segment) never increases the gradient variance, and
  the removed amount is exactly the expected conditional variance, reusing
  `est_total_variance`. The conditional variance **share** reported by the Python
  audit is the ratio of this drop to the sampled-arm variance.
* `audit_zero_variance_group_no_signal` is new: when the reward is constant on the
  group, every self-inclusive/LOO advantage vanishes identically, so the gradient
  is zero — a zero-variance group is never an improvement, regardless of variance.
-/

open scoped BigOperators

namespace Frontier

open FinProb

variable {Ω : Type} [Fintype Ω]

/-- `Layer: L3` (lemma reuse, not a new result).

The self-inclusive group mean scales the expected first-order term by `(K-1)/K`. -/
theorem audit_self_inclusive_scaling
    (d : FinProb Ω) (K : ℕ) (hK : 0 < K)
    (X D : GroupIndex K → Ω → ℚ) (g : ℚ)
    (hdiag : ∀ i, d.E (fun ω => X i ω * D i ω) = g)
    (hcross : ∀ i j, i ≠ j → d.E (fun ω => X j ω * D i ω) = 0) :
    ∀ i, d.E (fun ω => (X i ω - (1 / (K : ℚ)) * ∑ j, X j ω) * D i ω)
      = ((K - 1 : ℕ) : ℚ) / (K : ℚ) * g :=
  est_self_inclusive_baseline_scaling_at_piTheta d K hK X D g hdiag hcross

/-- `Layer: L3` (lemma reuse, not a new result).

The leave-one-out baseline is unbiased under the group-independence hypotheses. -/
theorem audit_loo_unbiased
    (d : FinProb Ω) (K : ℕ) (hK : 1 < K)
    (X D : GroupIndex K → Ω → ℚ) (g : ℚ)
    (hdiag : ∀ i, d.E (fun ω => X i ω * D i ω) = g)
    (hcross : ∀ i j, i ≠ j → d.E (fun ω => X j ω * D i ω) = 0) :
    ∀ i, d.E (fun ω => (X i ω - (1 / (((K - 1 : ℕ)) : ℚ))
        * ∑ j ∈ Finset.univ.erase i, X j ω) * D i ω) = g :=
  est_loo_baseline_unbiased_at_piTheta d K hK X D g hdiag hcross

/-- `Layer: L3` (new).

Naive `K/(K-1)` scale compensation of the baseline is a **different estimator**,
not the debiasing of the self-inclusive mean: its expected first-order term is
`g − g/(K-1) = ((K-2)/(K-1))·g`. At `K = 2` it therefore vanishes
identically under the diagonal/cross hypotheses; this is not a general zero-gradient
claim for every group size. -/
theorem audit_scale_compensated_bias
    (d : FinProb Ω) (K : ℕ) (hK : 1 < K)
    (X D : GroupIndex K → Ω → ℚ) (g : ℚ)
    (hdiag : ∀ i, d.E (fun ω => X i ω * D i ω) = g)
    (hcross : ∀ i j, i ≠ j → d.E (fun ω => X j ω * D i ω) = 0) :
    ∀ i, d.E (fun ω => (X i ω - ((K : ℚ) / ((K : ℚ) - 1))
        * ((1 / (K : ℚ)) * ∑ j, X j ω)) * D i ω)
      = ((K : ℚ) - 2) / ((K : ℚ) - 1) * g := by
  intro i
  have hsplit : (fun ω => (X i ω - ((K : ℚ) / ((K : ℚ) - 1))
        * ((1 / (K : ℚ)) * ∑ j, X j ω)) * D i ω)
      = fun ω => X i ω * D i ω
        - (((K : ℚ) / ((K : ℚ) - 1)) * (1 / (K : ℚ))) * ((∑ j, X j ω) * D i ω) := by
    funext ω
    ring
  rw [hsplit, E_sub, E_mul_left, hdiag i]
  have hsum : d.E (fun ω => (∑ j, X j ω) * D i ω) = g := by
    have hpt : (fun ω => (∑ j, X j ω) * D i ω)
        = fun ω => ∑ j, X j ω * D i ω := by
      funext ω
      exact Finset.sum_mul ..
    rw [hpt, E_univ_sum, Finset.sum_eq_single i]
    · exact hdiag i
    · intro j _ hj
      exact hcross i j hj.symm
    · intro hmem
      exact absurd (Finset.mem_univ i) hmem
  rw [hsum]
  have hK1 : (K : ℚ) - 1 ≠ 0 := by
    have : (1 : ℚ) < (K : ℚ) := by exact_mod_cast hK
    linarith
  have hK0 : (K : ℚ) ≠ 0 := by
    have : (0 : ℚ) < (K : ℚ) := by
      have : 0 < K := lt_trans Nat.zero_lt_one hK
      exact_mod_cast this
    linarith
  field_simp
  ring

/-- `Layer: L3` (new).

Weighted-baseline unbiasedness condition. For any normalised weights `w` and the
group-mean score `D̄ = (1/K) Σ i, D i`, the expected first-order term is
`g − E[b·D̄]`. Hence the weighted baseline is unbiased **iff** `E[b·D̄] = 0`;
weights depending on the analysed rollout's own realisation violate the cross
condition in general, and this identity is what the Python audit measures. -/
theorem audit_weighted_baseline_unbiased_iff
    (d : FinProb Ω) (K : ℕ) (_hK : 0 < K)
    (X D : GroupIndex K → Ω → ℚ) (g : ℚ)
    (w : GroupIndex K → Ω → ℚ) (W : Ω → ℚ)
    (_hW : ∀ ω, W ω = ∑ j, w j ω) (_hW0 : ∀ ω, W ω ≠ 0)
    (hdiag : ∀ i, d.E (fun ω => X i ω * D i ω) = g) :
    ∀ i, d.E (fun ω => (X i ω - (∑ j, w j ω * X j ω) / W ω) * D i ω) = g
      ↔ d.E (fun ω => ((∑ j, w j ω * X j ω) / W ω) * D i ω) = 0 := by
  intro i
  have hsplit : (fun ω => (X i ω - (∑ j, w j ω * X j ω) / W ω) * D i ω)
      = fun ω => X i ω * D i ω - ((∑ j, w j ω * X j ω) / W ω) * D i ω := by
    funext ω
    ring
  have hid : d.E (fun ω => (X i ω - (∑ j, w j ω * X j ω) / W ω) * D i ω)
      = g - d.E (fun ω => ((∑ j, w j ω * X j ω) / W ω) * D i ω) := by
    rw [hsplit, E_sub, hdiag i]
  rw [hid]
  constructor <;> intro h
  · linarith
  · rw [h, sub_zero]

/-- `Layer: L3` (new, corollary).

If `E[b·D̄] = 0` and the diagonal term is `g`, the weighted baseline is unbiased. -/
theorem audit_weighted_baseline_unbiased_of_cross_zero
    (d : FinProb Ω) (K : ℕ) (_hK : 0 < K)
    (X D : GroupIndex K → Ω → ℚ) (g : ℚ)
    (w : GroupIndex K → Ω → ℚ) (W : Ω → ℚ)
    (_hW : ∀ ω, W ω = ∑ j, w j ω) (_hW0 : ∀ ω, W ω ≠ 0)
    (hdiag : ∀ i, d.E (fun ω => X i ω * D i ω) = g)
    (hcross : ∀ i, d.E (fun ω => ((∑ j, w j ω * X j ω) / W ω) * D i ω) = 0) :
    ∀ i, d.E (fun ω => (X i ω - (∑ j, w j ω * X j ω) / W ω) * D i ω) = g := by
  intro i
  exact (audit_weighted_baseline_unbiased_iff d K _hK X D g w W _hW _hW0 hdiag i).2 (hcross i)

/-- `Layer: L2` (new).

Rao–Blackwellisation over the confidence channel never increases the gradient
variance: writing `m` for the conditional mean of the gradient estimator given
the solve segment `Y`, the total-variance decomposition gives
`Var(G) = E[Var(G | Y)] + Var(m(Y)) ≥ Var(m(Y))`, and the removed amount is
exactly `E[Var(G | Y)]` (the sum of within-slice variances). -/
theorem audit_rao_blackwell_variance_drop
    {κ : Type} [Fintype κ] [DecidableEq κ]
    (P : FinProb Ω) (Y : Ω → κ) (G : Ω → ℚ)
    (m : FinProb.CondMean P Y G) :
    P.Var G - P.Var (fun ω => m.c (Y ω)) = ∑ y, P.sliceVar Y G m y := by
  rw [est_total_variance P Y G m]
  ring

/-- `Layer: L2` (new, corollary).

The conditional-mean (exact-confidence) arm has variance no larger than the
sampled arm, because each within-slice variance is a sum of nonnegative terms. -/
theorem audit_rao_blackwell_variance_nonincreasing
    {κ : Type} [Fintype κ] [DecidableEq κ]
    (P : FinProb Ω) (Y : Ω → κ) (G : Ω → ℚ)
    (m : FinProb.CondMean P Y G) :
    P.Var (fun ω => m.c (Y ω)) ≤ P.Var G := by
  have hnn : 0 ≤ ∑ y, P.sliceVar Y G m y := by
    simp only [FinProb.sliceVar]
    apply Finset.sum_nonneg
    intro y _
    apply Finset.sum_nonneg
    intro ω hω
    have hw := P.nonneg ω
    exact mul_nonneg hw (sq_nonneg _)
  rw [est_total_variance P Y G m]
  linarith

omit [Fintype Ω] in
/-- `Layer: L3` (new).

A zero-variance group carries no gradient: if every reward in the group equals a
common constant `c`, then both the self-inclusive and the leave-one-out advantage
vanish identically, so the estimator is exactly zero for every realisation.
Zero gradient variance here is **not** a variance-reduction improvement. -/
theorem audit_zero_variance_group_no_signal
    (K : ℕ) (hK : 1 < K) (c : ℚ) (X : GroupIndex K → Ω → ℚ)
    (hconst : ∀ i ω, X i ω = c) (D : GroupIndex K → Ω → ℚ) :
    (∀ i ω, (X i ω - (1 / (K : ℚ)) * ∑ j, X j ω) * D i ω = 0)
      ∧ (∀ i ω, (X i ω - (1 / (((K - 1 : ℕ)) : ℚ))
          * ∑ j ∈ Finset.univ.erase i, X j ω) * D i ω = 0) := by
  have hKm1 : (((K - 1 : ℕ)) : ℚ) = (K : ℚ) - 1 := by
    rw [Nat.cast_sub (le_of_lt hK), Nat.cast_one]
  have hK0 : (K : ℚ) ≠ 0 := by
    have : (0 : ℚ) < (K : ℚ) := by
      have : 0 < K := lt_trans Nat.zero_lt_one hK
      exact_mod_cast this
    linarith
  have hK1 : (K : ℚ) - 1 ≠ 0 := by
    have : (1 : ℚ) < (K : ℚ) := by exact_mod_cast hK
    linarith
  have hsum : ∀ ω, ∑ j, X j ω = (K : ℚ) * c := by
    intro ω
    simp [hconst, Finset.sum_const, nsmul_eq_mul]
  have herase : ∀ (i : GroupIndex K) ω,
      ∑ j ∈ Finset.univ.erase i, X j ω = ((K : ℚ) - 1) * c := by
    intro i ω
    rw [Finset.sum_erase_eq_sub (Finset.mem_univ i), hsum ω, hconst i ω]
    ring
  constructor
  · intro i ω
    rw [hsum ω, hconst i ω]
    field_simp
    ring
  · intro i ω
    rw [herase i ω, hconst i ω, hKm1]
    field_simp
    ring

end Frontier

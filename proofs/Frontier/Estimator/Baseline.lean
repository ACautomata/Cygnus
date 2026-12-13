import Frontier.Layers.Prob

/-!
# E4: group-baseline scaling and leave-one-out unbiasedness at `π_θ`

`Layer: L3` (group layer: `K` rollouts sharing one question).

`π_θ` is the synchronous policy (`trainer_mode = sync`). Two estimators of the group
baseline are compared:

* the self-inclusive group mean `(1/K) ∑ j, X j` — it scales the first-order term by
  `1 - 1/K` and is therefore **not** unbiased;
* the leave-one-out (LOO) mean `(1/(K-1)) ∑ j ∈ univ.erase i, X j` — it is unbiased
  at `π_θ` provided the group rollouts are independent given the question and the
  score has zero mean.

The concrete consequences of "independent rollouts given the question + zero-mean score"
(on-diagonal term `g`, zero score mean, zero cross terms) are **hypotheses** of the two
main theorems. The product-measure construction of the joint law is out of scope here.

Truncated importance sampling (E6) is only partially formalised: `truncate` (a `min`
with the clipping level) is a different weight from the ideal one, so every unbiasedness
statement below applies to the **pre-truncation ideal estimator** at synchronous `π_θ`.
Effective sample size (ESS) is a diagnostic for the hypotheses, never a theorem.
-/

open scoped BigOperators

namespace Frontier

namespace FinProb

variable {Ω : Type} [Fintype Ω]

/-- `Layer: agnostic`.

Expectation of a finite sum over an arbitrary finite index set. -/
theorem E_finset_sum {ι : Type} [Fintype ι] (P : FinProb Ω) (s : Finset ι)
    (X : ι → Ω → ℚ) :
    P.E (fun ω => ∑ j ∈ s, X j ω) = ∑ j ∈ s, P.E (X j) := by
  simp only [E, Finset.mul_sum]
  exact Finset.sum_comm

/-- `Layer: agnostic`.

Expectation of a finite sum over the full index type. -/
theorem E_univ_sum {ι : Type} [Fintype ι] (P : FinProb Ω) (X : ι → Ω → ℚ) :
    P.E (fun ω => ∑ j, X j ω) = ∑ j, P.E (X j) := by
  simpa using E_finset_sum P Finset.univ X

end FinProb

open FinProb

/-- `Layer: L3`.

Self-inclusive group baseline at `π_θ` (synchronous `trainer_mode = sync`).

With `K` rollouts in a group, the baseline `(1/K) ∑ j, X j` includes the analysed
rollout `i` itself. Its contribution `(1/K) · g` does not cancel, so the expected
first-order term is scaled by the exact factor `1 - 1/K`:

`E_θ[(X i - (1/K) ∑ j, X j) · D i] = (1 - 1/K) · g`.

`hdiag`, `hscore` and `hcross` are the concrete consequences of independent group
rollouts given the question and a zero-mean score; the product-measure construction is
out of scope (see the module docstring). In particular this statement is **not** an
unbiasedness claim. -/
theorem est_self_inclusive_baseline_scaling_at_piTheta
    {Ω : Type} [Fintype Ω]
    (d : FinProb Ω) (K : ℕ) (hK : 0 < K)
    (X D : Fin K → Ω → ℚ) (g : ℚ)
    (hdiag : ∀ i, d.E (fun ω => X i ω * D i ω) = g)
    (hscore : ∀ i, d.E (D i) = 0)
    (hcross : ∀ i j, i ≠ j → d.E (fun ω => X j ω * D i ω) = 0) :
    ∀ i, d.E (fun ω => (X i ω - (1 / (K : ℚ)) * ∑ j, X j ω) * D i ω)
      = (1 - 1 / (K : ℚ)) * g := by
  intro i
  have hsplit : (fun ω => (X i ω - (1 / (K : ℚ)) * ∑ j, X j ω) * D i ω)
      = fun ω => X i ω * D i ω
          - (1 / (K : ℚ)) * ((∑ j, X j ω) * D i ω) := by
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
  ring

/-- `Layer: L3`.

Leave-one-out group baseline at `π_θ` (synchronous `trainer_mode = sync`).

With `K > 1`, the baseline `(1/(K-1)) ∑ j ∈ univ.erase i, X j` excludes the analysed
rollout `i`. All cross terms vanish by `hcross`, so the expected first-order term is
exactly `g`:

`E_θ[(X i - (1/(K-1)) ∑ j ∈ univ.erase i, X j) · D i] = g`.

The hypotheses encode the consequences of independent group rollouts given the question
and a zero-mean score; the product-measure construction is out of scope. The LOO mean
requires the group rollouts to be independent given the question, and the score mean to
be zero; these are assumed here, not constructed. -/
theorem est_loo_baseline_unbiased_at_piTheta
    {Ω : Type} [Fintype Ω]
    (d : FinProb Ω) (K : ℕ) (hK : 1 < K)
    (X D : Fin K → Ω → ℚ) (g : ℚ)
    (hdiag : ∀ i, d.E (fun ω => X i ω * D i ω) = g)
    (hscore : ∀ i, d.E (D i) = 0)
    (hcross : ∀ i j, i ≠ j → d.E (fun ω => X j ω * D i ω) = 0) :
    ∀ i, d.E (fun ω => (X i ω - (1 / ((K : ℚ) - 1))
        * ∑ j ∈ Finset.univ.erase i, X j ω) * D i ω) = g := by
  intro i
  have hsplit : (fun ω => (X i ω - (1 / ((K : ℚ) - 1))
      * ∑ j ∈ Finset.univ.erase i, X j ω) * D i ω)
      = fun ω => X i ω * D i ω
          - (1 / ((K : ℚ) - 1))
            * ((∑ j ∈ Finset.univ.erase i, X j ω) * D i ω) := by
    funext ω
    ring
  rw [hsplit, E_sub, E_mul_left, hdiag i]
  have hsum : d.E (fun ω => (∑ j ∈ Finset.univ.erase i, X j ω) * D i ω) = 0 := by
    have hpt : (fun ω => (∑ j ∈ Finset.univ.erase i, X j ω) * D i ω)
        = fun ω => ∑ j ∈ Finset.univ.erase i, X j ω * D i ω := by
      funext ω
      exact Finset.sum_mul ..
    rw [hpt, E_finset_sum]
    exact Finset.sum_eq_zero
      (fun j hj => hcross i j (Finset.ne_of_mem_erase hj).symm)
  rw [hsum, mul_zero, sub_zero]

/-! ## A satisfiable instance of the hypotheses (K = 2, 2 × 2 product space) -/

/-- The uniform distribution on the `2 × 2` product space: two rollouts times two draws. -/
def uniform22 : FinProb (Fin 2 × Fin 2) where
  w := fun _ => 1 / 4
  nonneg := by intro ω; norm_num
  total := by
    rw [Fintype.sum_prod_type]
    norm_num [Fin.sum_univ_two]

/-- Indicator of "rollout `j` drew `t = 0`"; zero for the other rollout. -/
def Xw (j : Fin 2) (ω : Fin 2 × Fin 2) : ℚ :=
  if ω.1 = j ∧ ω.2 = 0 then 1 else 0

/-- Signed draw indicator carried only by rollout `i`; its mean is zero. -/
def Dw (i : Fin 2) (ω : Fin 2 × Fin 2) : ℚ :=
  if ω.1 = i then (if ω.2 = 0 then 1 else -1) else 0

/-- `Layer: L3`.

Diagonal term of the `2 × 2` witness: `E[X i · D i] = 1/4`. -/
theorem uniform22_diag (i : Fin 2) :
    uniform22.E (fun ω => Xw i ω * Dw i ω) = 1 / 4 := by
  fin_cases i <;>
    norm_num [FinProb.E, uniform22, Xw, Dw, Fintype.sum_prod_type, Fin.sum_univ_two]

/-- `Layer: L3`.

The score has zero mean on every rollout of the witness. -/
theorem uniform22_score (i : Fin 2) : uniform22.E (Dw i) = 0 := by
  fin_cases i <;>
    norm_num [FinProb.E, uniform22, Dw, Fintype.sum_prod_type, Fin.sum_univ_two]

/-- `Layer: L3`.

Cross terms vanish on the witness: `X j · D i ≡ 0` for `i ≠ j`. -/
theorem uniform22_cross {i j : Fin 2} (h : i ≠ j) :
    uniform22.E (fun ω => Xw j ω * Dw i ω) = 0 := by
  fin_cases i <;> fin_cases j <;> first | exact absurd rfl h |
    norm_num [FinProb.E, uniform22, Xw, Dw, Fintype.sum_prod_type, Fin.sum_univ_two]

/-- `Layer: L3`.

The three hypotheses of the E4 theorems are jointly satisfiable with `g = 1/4 ≠ 0`, so
they are not vacuous and the scaling factor `1 - 1/K` is not an artefact of an empty
hypothesis set. Witness: the uniform `2 × 2` product space (rollout `i ∈ {0,1}` times a
draw `t ∈ {0,1}`), `X j = 1` iff the draw is `0` and the rollout is `j`, and
`D i = ±1` on rollout `i` (mean zero), `0` elsewhere. -/
theorem est_baseline_hypotheses_satisfiable_witness :
    ∃ (d : FinProb (Fin 2 × Fin 2)) (X D : Fin 2 → Fin 2 × Fin 2 → ℚ) (g : ℚ),
      (∀ i, d.E (fun ω => X i ω * D i ω) = g) ∧
      (∀ i, d.E (D i) = 0) ∧
      (∀ i j, i ≠ j → d.E (fun ω => X j ω * D i ω) = 0) ∧
      g ≠ 0 := by
  refine ⟨uniform22, Xw, Dw, 1 / 4, ?_, ?_, ?_, by norm_num⟩
  · intro i; exact uniform22_diag i
  · intro i; exact uniform22_score i
  · intro i j h; exact uniform22_cross h

/-- `Layer: L3`.

Self-inclusive expectation on the witness: `E[(X i - (1/2)(X 0 + X 1)) · D i] = 1/8`. -/
theorem uniform22_self_inclusive (i : Fin 2) :
    uniform22.E (fun ω => (Xw i ω - (1 / 2 : ℚ) * ∑ j, Xw j ω) * Dw i ω) = 1 / 8 := by
  have h := est_self_inclusive_baseline_scaling_at_piTheta (d := uniform22) (K := 2)
    (hK := by norm_num) (X := Xw) (D := Dw) (g := 1 / 4)
    (fun i => uniform22_diag i) (fun i => uniform22_score i)
    (fun i j hij => uniform22_cross hij) i
  have h8 : (1 - 1 / ((2 : ℕ) : ℚ)) * (1 / 4) = 1 / 8 := by norm_num
  rw [h8] at h
  simpa using h

/-- `Layer: L3`.

The self-inclusive baseline is **not** unbiased at `π_θ`: on the explicit `K = 2`
witness with `g = 1/4 ≠ 0`, the expected first-order term is `(1/2) · g = 1/8`, which
differs from `g = 1/4`. This is the sharpest form of the E4 statement `1 - 1/K ≠ 1`. -/
theorem est_self_inclusive_not_unbiased_witness :
    ∃ (d : FinProb (Fin 2 × Fin 2)) (X D : Fin 2 → Fin 2 × Fin 2 → ℚ) (g : ℚ) (i : Fin 2),
      (∀ i, d.E (fun ω => X i ω * D i ω) = g) ∧
      (∀ i, d.E (D i) = 0) ∧
      (∀ i j, i ≠ j → d.E (fun ω => X j ω * D i ω) = 0) ∧
      g ≠ 0 ∧
      d.E (fun ω => (X i ω - (1 / (2 : ℚ)) * ∑ j, X j ω) * D i ω) = (1 / 2) * g ∧
      (1 / 2) * g ≠ g := by
  refine ⟨uniform22, Xw, Dw, 1 / 4, 0, ?_, ?_, ?_, by norm_num, ?_, by norm_num⟩
  · intro i; exact uniform22_diag i
  · intro i; exact uniform22_score i
  · intro i j h; exact uniform22_cross h
  · rw [uniform22_self_inclusive]
    norm_num

/-! ## E6: truncated importance sampling -/

/-- `Layer: L3`.

E6 witness: truncating the importance weight `w = 3/2` at level `τ = 1` gives weight
`1 ≠ 3/2`. Hence a truncated estimator is **not** the ideal importance-weighted
estimator: every unbiasedness statement of this file is stated for the pre-truncation
ideal estimator at synchronous `π_θ` (`trainer_mode = sync`). ESS measures how far the
weight distribution is from uniform; it diagnoses whether the hypotheses are plausible
and is never used as a theorem. -/
theorem est_tis_truncation_differs_witness :
    min (3 / 2 : ℚ) 1 = 1 ∧ min (3 / 2 : ℚ) 1 ≠ 3 / 2 := by
  have hle : (1 : ℚ) ≤ 3 / 2 := by norm_num
  rw [min_eq_right hle]
  exact ⟨rfl, by norm_num⟩

end Frontier

import Mathlib

/-!
# T5: finite-policy iterative optimisation — exact objective ascent

`Layer: L3` (policy-update layer).

The T5 Python study compares exact finite-policy optimisation trajectories against
static optima.  The static optimum is a vertex of the linear objective
`L(π) = Σ i, π i * r i`; reaching it by an iterative rule is a separate question.
This module formalises the basic guarantee of the declared finite update rule:

* `policy_update_sum_one` / `policy_update_nonnegative`: clipping at zero and
  renormalising preserves a probability distribution whenever the normaliser is
  positive.
* `policy_update_objective_gain`: the exact one-step objective change is the
  weighted advantage numerator over the normaliser.
* `policy_update_gain_of_unclipped`: when no component is clipped, the update is
  the multiplicative surrogate `π i * (1 + η * G i)` with the baseline-free target
  `G i = π i * (r i - L(π))`; then the objective increases by
  `η * Σ i, G i ^ 2 / Z ≥ 0`, strictly when a target component is nonzero.
* `policy_update_stationary_of_zero_gradient`: if every target component vanishes
  (for example because all action rewards are equal), the update is the identity,
  so a non-optimal policy can stall forever.  This is the formal counterpart of
  the Python zero-gradient / within-group-tie failure mode.

The concrete rational trajectories of the Python report are *not* formalised here;
they are checked independently by `proofs/verifiers/recompute_policy_optimization.py`.
-/

namespace Frontier

/-- Expected objective of a finite policy `π` against action rewards `r`. -/
def policyObjective {n : ℕ} (r π : Fin n → ℚ) : ℚ :=
  ∑ i, π i * r i

/-- Baseline-free policy-gradient target `G i = π i * (r i - L(π))`. -/
def policyTarget {n : ℕ} (r π : Fin n → ℚ) (i : Fin n) : ℚ :=
  π i * (r i - policyObjective r π)

/-- Clipped multiplicative factor `max 0 (1 + η * G i)`. -/
def policyFactor {n : ℕ} (η : ℚ) (r π : Fin n → ℚ) (i : Fin n) : ℚ :=
  max 0 (1 + η * policyTarget r π i)

/-- Unnormalised updated weight. -/
def policyRaw {n : ℕ} (η : ℚ) (r π : Fin n → ℚ) (i : Fin n) : ℚ :=
  π i * policyFactor η r π i

/-- Normaliser of the updated weights. -/
def policyNorm {n : ℕ} (η : ℚ) (r π : Fin n → ℚ) : ℚ :=
  ∑ i, policyRaw η r π i

/-- Normalised one-step update of the finite policy. -/
def policyStep {n : ℕ} (η : ℚ) (r π : Fin n → ℚ) (i : Fin n) : ℚ :=
  policyRaw η r π i / policyNorm η r π

/-- Target components sum to zero for any policy. -/
theorem policy_sum_target_eq_zero {n : ℕ} (r π : Fin n → ℚ)
    (hsum : ∑ i, π i = 1) :
    ∑ i, policyTarget r π i = 0 := by
  unfold policyTarget policyObjective
  have h : ∀ i, π i * (r i - ∑ j, π j * r j)
      = π i * r i - (∑ j, π j * r j) * π i := by
    intro i
    ring
  simp_rw [h]
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hsum]
  ring

/-- `Layer: T5` (new). Normalisation preserves total mass one. -/
theorem policy_update_sum_one {n : ℕ} (r π : Fin n → ℚ) (η : ℚ)
    (hZ : policyNorm η r π ≠ 0) :
    ∑ i, policyStep η r π i = 1 := by
  unfold policyStep
  rw [← Finset.sum_div]
  exact div_self hZ

/-- `Layer: T5` (new). A nonnegative policy stays nonnegative after a positive
normalisation. -/
theorem policy_update_nonnegative {n : ℕ} (r π : Fin n → ℚ) (η : ℚ)
    (hπ : ∀ i, 0 ≤ π i) (hZ : 0 < policyNorm η r π) :
    ∀ i, 0 ≤ policyStep η r π i := by
  intro i
  unfold policyStep
  exact div_nonneg
    (mul_nonneg (hπ i) (le_max_left 0 _))
    (le_of_lt hZ)

/-- `Layer: T5` (new). Exact one-step expected-objective change. -/
theorem policy_update_objective_gain {n : ℕ} (r π : Fin n → ℚ) (η : ℚ)
    (hZ : policyNorm η r π ≠ 0) :
    policyObjective r (policyStep η r π) - policyObjective r π =
      (∑ i, policyRaw η r π i * (r i - policyObjective r π)) /
        policyNorm η r π := by
  have h_step : policyObjective r (policyStep η r π)
      = (∑ i, policyRaw η r π i * r i) / policyNorm η r π := by
    unfold policyObjective policyStep
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [h_step]
  have h_num : (∑ i, policyRaw η r π i * (r i - policyObjective r π))
      = (∑ i, policyRaw η r π i * r i)
        - policyObjective r π * (∑ i, policyRaw η r π i) := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have h_sum : (∑ i, policyRaw η r π i) = policyNorm η r π := rfl
  rw [h_num, h_sum]
  field_simp [hZ]

/-- `Layer: T5` (new). Without clipping, the objective gain is
`η * Σ i, G i ^ 2 / Z`. -/
theorem policy_update_gain_of_unclipped {n : ℕ} (r π : Fin n → ℚ) (η : ℚ)
    (hsum : ∑ i, π i = 1) (hZ : policyNorm η r π ≠ 0)
    (hpos : ∀ i, 0 ≤ 1 + η * policyTarget r π i) :
    policyObjective r (policyStep η r π) - policyObjective r π =
      η * (∑ i, (policyTarget r π i) ^ 2) / policyNorm η r π := by
  rw [policy_update_objective_gain r π η hZ]
  have hraw : ∀ i, policyRaw η r π i = π i * (1 + η * policyTarget r π i) := by
    intro i
    unfold policyRaw policyFactor
    rw [max_eq_right (hpos i)]
  have hnum : (∑ i, policyRaw η r π i * (r i - policyObjective r π))
      = η * (∑ i, (policyTarget r π i) ^ 2) := by
    have hsplit : ∀ i, policyRaw η r π i * (r i - policyObjective r π)
        = policyTarget r π i + η * (policyTarget r π i) ^ 2 := by
      intro i
      rw [hraw i]
      unfold policyTarget
      ring
    simp_rw [hsplit]
    rw [Finset.sum_add_distrib, Finset.mul_sum, policy_sum_target_eq_zero r π hsum, zero_add]
  rw [hnum]

/-- `Layer: T5` (new). The unclipped objective gain is nonnegative. -/
theorem policy_update_gain_nonnegative {n : ℕ} (r π : Fin n → ℚ) (η : ℚ)
    (hsum : ∑ i, π i = 1)
    (hZ : policyNorm η r π ≠ 0) (hZpos : 0 ≤ policyNorm η r π)
    (hη : 0 ≤ η)
    (hpos : ∀ i, 0 ≤ 1 + η * policyTarget r π i) :
    0 ≤ policyObjective r (policyStep η r π) - policyObjective r π := by
  rw [policy_update_gain_of_unclipped r π η hsum hZ hpos]
  apply div_nonneg _ hZpos
  apply mul_nonneg hη
  apply Finset.sum_nonneg
  intro i _
  exact sq_nonneg _

/-- `Layer: T5` (new). If some target component is nonzero, the unclipped gain is
strictly positive. -/
theorem policy_update_gain_strict_of_target_ne_zero {n : ℕ} (r π : Fin n → ℚ) (η : ℚ)
    (hsum : ∑ i, π i = 1)
    (hZ : policyNorm η r π ≠ 0) (hZpos : 0 < policyNorm η r π)
    (hη : 0 < η)
    (hpos : ∀ i, 0 ≤ 1 + η * policyTarget r π i)
    (hnonzero : ∃ i, policyTarget r π i ≠ 0) :
    0 < policyObjective r (policyStep η r π) - policyObjective r π := by
  rw [policy_update_gain_of_unclipped r π η hsum hZ hpos]
  apply div_pos _ hZpos
  apply mul_pos hη
  obtain ⟨i, hi⟩ := hnonzero
  have hsqpos : 0 < (policyTarget r π i) ^ 2 := sq_pos_of_ne_zero hi
  exact Finset.sum_pos' (fun j _ => sq_nonneg _) ⟨i, Finset.mem_univ i, hsqpos⟩

/-- `Layer: T5` (new). Constant rewards make every baseline-free target vanish. -/
theorem policy_target_zero_of_constant_reward {n : ℕ} (r π : Fin n → ℚ) (c : ℚ)
    (hr : ∀ i, r i = c) (hsum : ∑ i, π i = 1) :
    ∀ i, policyTarget r π i = 0 := by
  intro i
  unfold policyTarget policyObjective
  simp only [hr]
  rw [show (∑ j, π j * c) = c * (∑ j, π j) by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring]
  rw [hsum]
  ring

/-- `Layer: T5` (new). A zero target makes the update an exact fixed point: a
non-optimal policy with zero gradient cannot move. -/
theorem policy_update_stationary_of_zero_gradient {n : ℕ} (r π : Fin n → ℚ) (η : ℚ)
    (hsum : ∑ i, π i = 1)
    (hzero : ∀ i, policyTarget r π i = 0) :
    policyStep η r π = π := by
  have hraw : ∀ j, policyRaw η r π j = π j := by
    intro j
    unfold policyRaw policyFactor
    rw [hzero j]
    norm_num
  have hnorm : policyNorm η r π = 1 := by
    unfold policyNorm
    simp [hraw, hsum]
  funext i
  unfold policyStep
  rw [hraw i, hnorm, div_one]

end Frontier

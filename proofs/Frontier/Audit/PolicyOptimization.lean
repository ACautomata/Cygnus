import Mathlib

/-! # Finite-policy iterative optimisation: mass preservation and objective gain.
Finite `ℚ` algebra of the declared update; concrete trajectories are not formalized. -/
namespace Frontier

def policyObjective {n : ℕ} (r π : Fin n → ℚ) : ℚ := ∑ i, π i * r i
def policyTarget {n : ℕ} (r π : Fin n → ℚ) (i : Fin n) : ℚ := π i * (r i - policyObjective r π)
def policyFactor {n : ℕ} (η : ℚ) (r π : Fin n → ℚ) (i : Fin n) : ℚ :=
  max 0 (1 + η * policyTarget r π i)
def policyRaw {n : ℕ} (η : ℚ) (r π : Fin n → ℚ) (i : Fin n) : ℚ := π i * policyFactor η r π i
def policyNorm {n : ℕ} (η : ℚ) (r π : Fin n → ℚ) : ℚ := ∑ i, policyRaw η r π i
def policyStep {n : ℕ} (η : ℚ) (r π : Fin n → ℚ) (i : Fin n) : ℚ :=
  policyRaw η r π i / policyNorm η r π
/-- The centered targets `π i * (r i - L(π))` of a probability vector sum to zero. -/
theorem policy_sum_target_eq_zero {n : ℕ} (r π : Fin n → ℚ) (hsum : ∑ i, π i = 1) :
    ∑ i, policyTarget r π i = 0 := by
  simp only [policyTarget, policyObjective, mul_sub, Finset.sum_sub_distrib]
  rw [← Finset.sum_mul, hsum, one_mul, sub_self]
/-- A nonzero normaliser makes the multiplicative step a probability vector again. -/
theorem policy_update_sum_one {n : ℕ} (r π : Fin n → ℚ) (η : ℚ)
    (hZ : policyNorm η r π ≠ 0) : ∑ i, policyStep η r π i = 1 := by
  simp only [policyStep]
  rw [← Finset.sum_div]
  exact div_self hZ
/-- Non-negative weights and a positive normaliser give a non-negative step. -/
theorem policy_update_nonnegative {n : ℕ} (r π : Fin n → ℚ) (η : ℚ)
    (hπ : ∀ i, 0 ≤ π i) (hZ : 0 < policyNorm η r π) :
    ∀ i, 0 ≤ policyStep η r π i := by
  intro i
  unfold policyStep
  exact div_nonneg (mul_nonneg (hπ i) (le_max_left 0 _)) (le_of_lt hZ)
/-- One-step objective change equals the weighted advantage numerator over the normaliser. -/
theorem policy_update_objective_gain {n : ℕ} (r π : Fin n → ℚ) (η : ℚ)
    (hZ : policyNorm η r π ≠ 0) :
    policyObjective r (policyStep η r π) - policyObjective r π =
      (∑ i, policyRaw η r π i * (r i - policyObjective r π)) / policyNorm η r π := by
  have h_step : policyObjective r (policyStep η r π)
      = (∑ i, policyRaw η r π i * r i) / policyNorm η r π := by
    simp only [policyObjective, policyStep, Finset.sum_div]
    exact Finset.sum_congr rfl fun i _ => by ring
  have h_num : (∑ i, policyRaw η r π i * (r i - policyObjective r π))
      = (∑ i, policyRaw η r π i * r i) - policyObjective r π * (∑ i, policyRaw η r π i) := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h_step, h_num]
  change (∑ i, policyRaw η r π i * r i) / policyNorm η r π - policyObjective r π
    = ((∑ i, policyRaw η r π i * r i) - policyObjective r π * policyNorm η r π)
        / policyNorm η r π
  field_simp [hZ]

end Frontier

import Frontier.Layers.Protocol

/-! # Mechanism-layer reward: format validity, imputation and the RLCR label -/

namespace Frontier.Mechanism

/-- A format-valid attempt with correctness indicator `0` or `1` and confidence in
`[0, 1]` scores at least `1/2`. -/
theorem mech_reward_ge_half_of_format_valid (c q : ℚ) (hc : c = 0 ∨ c = 1)
    (h0 : 0 ≤ q) (h1 : q ≤ 1) : 1 / 2 ≤ rewardOf true c q := by
  rw [rewardOf_true]
  rcases hc with rfl | rfl
  · nlinarith
  · nlinarith [sq_nonneg (1 - q)]

/-- A format-invalid attempt scores `0`. -/
theorem mech_reward_eq_zero_of_format_invalid (c q : ℚ) : rewardOf false c q = 0 :=
  rewardOf_false c q

/-- Sum of the valid reported confidences of a group. -/
def imputeSum : List ℚ → ℚ
  | [] => 0
  | x :: xs => x + imputeSum xs

/-- Number of valid reported confidences in a group. -/
def imputeCount : List ℚ → ℕ
  | [] => 0
  | _ :: xs => Nat.succ (imputeCount xs)

/-- Group-mean imputation of the valid reported confidences after one re-ask; a group
without any valid value imputes to `1/2`. -/
def impute (vals : List ℚ) : ℚ :=
  if imputeCount vals = 0 then 1 / 2 else imputeSum vals / (imputeCount vals : ℚ)

/-- The empty group imputes to `1/2`. -/
theorem impute_nil : impute ([] : List ℚ) = 1 / 2 := by
  simp [impute, imputeCount]

/-- A nonempty group imputes to the mean of its reported values. -/
theorem impute_cons (x : ℚ) (xs : List ℚ) :
    impute (x :: xs) = (x + imputeSum xs) / ((Nat.succ (imputeCount xs) : ℕ) : ℚ) := by
  simp [impute, imputeSum, imputeCount]

/-- The imputation of a two-value group is their mean. -/
theorem impute_pair (x y : ℚ) : impute [x, y] = (x + y) / 2 := by
  rw [impute_cons]
  simp [imputeSum, imputeCount]

/-- Reported values in `[0, 1]` impute into `[0, 1]`; the empty group imputes to `1/2`. -/
theorem mech_impute_mem_unit (vals : List ℚ) (h : ∀ v ∈ vals, 0 ≤ v ∧ v ≤ 1) :
    0 ≤ impute vals ∧ impute vals ≤ 1 := by
  have hbounds : ∀ xs : List ℚ, (∀ v ∈ xs, 0 ≤ v ∧ v ≤ 1) →
      0 ≤ imputeSum xs ∧ imputeSum xs ≤ (imputeCount xs : ℚ) := by
    intro xs
    induction xs with
    | nil => simp [imputeSum, imputeCount]
    | cons x xs ih =>
      intro hx
      have hx' : 0 ≤ x ∧ x ≤ 1 := hx x (by simp)
      have ih' := ih (fun v hv => hx v (by simp [hv]))
      simp only [imputeSum, imputeCount, Nat.cast_succ]
      constructor <;> linarith [hx'.1, hx'.2, ih'.1, ih'.2]
  cases vals with
  | nil => rw [impute_nil]; norm_num
  | cons x xs =>
    rw [impute_cons]
    have hb := hbounds (x :: xs) h
    have hpos : (0 : ℚ) < ((Nat.succ (imputeCount xs) : ℕ) : ℚ) := by
      exact_mod_cast Nat.succ_pos (imputeCount xs)
    exact ⟨div_nonneg hb.1 (le_of_lt hpos), (div_le_one hpos).mpr hb.2⟩

/-- A format-valid attempt whose group is imputed from values in `[0, 1]` scores at
least `1/2`. -/
theorem mech_imputed_reward_ge_half (c : ℚ) (hc : c = 0 ∨ c = 1)
    (vals : List ℚ) (h : ∀ v ∈ vals, 0 ≤ v ∧ v ≤ 1) :
    1 / 2 ≤ rewardOf true c (impute vals) := by
  obtain ⟨h0, h1⟩ := mech_impute_mem_unit vals h
  exact mech_reward_ge_half_of_format_valid c (impute vals) hc h0 h1

/-- Format predicate of the RLCR answer form: accepted exactly when the confidence label
is present. -/
def formatValidRLCR (hasConfidenceLabel : Bool) : Bool := hasConfidenceLabel

/-- The same solve text in RLCR form without a confidence label scores `0`. -/
theorem mech_rlcr_missing_label_reward_zero (c q : ℚ) :
    formatValidRLCR false = false ∧ rewardOf (formatValidRLCR false) c q = 0 := by
  refine ⟨rfl, ?_⟩
  rw [formatValidRLCR, rewardOf_false]

end Frontier.Mechanism

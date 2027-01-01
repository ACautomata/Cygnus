import Frontier.Layers.Protocol

/-! # Bimodal reward: logistic confidence gate and corner values -/

namespace Frontier.Mechanism

/-- Two-sided logistic gate joining the corners, normalized so that `s(0) = 0` and
`s(1) = 1`; `θ` is the midpoint and `τ > 0` the transition width. -/
noncomputable def gate (θ τ q : ℝ) : ℝ :=
  (Real.sigmoid ((q - θ) / τ) - Real.sigmoid ((-θ) / τ)) /
    (Real.sigmoid ((1 - θ) / τ) - Real.sigmoid ((-θ) / τ))

/-- The gate takes the left endpoint exactly: `s(0) = 0`. -/
theorem gate_zero (θ τ : ℝ) : gate θ τ 0 = 0 := by
  simp [gate]

/-- The gate takes the right endpoint exactly: `s(1) = 1` for `τ ≠ 0`. -/
theorem gate_one (θ τ : ℝ) (hτ : τ ≠ 0) : gate θ τ 1 = 1 := by
  have hsub : (1 - θ) / τ - (-θ) / τ = 1 / τ := by ring
  have hne : (1 - θ) / τ ≠ (-θ) / τ := by
    intro h
    rw [h, sub_self] at hsub
    exact one_div_ne_zero hτ hsub.symm
  have hD : Real.sigmoid ((1 - θ) / τ) - Real.sigmoid ((-θ) / τ) ≠ 0 := fun h =>
    hne (Real.sigmoid_injective (sub_eq_zero.mp h))
  simp only [gate]
  exact div_self hD

/-- For `θ ∈ (0, 1)`, `τ > 0`, the gate maps `[0, 1]` into itself. -/
theorem gate_mem_unit (θ τ : ℝ) (hθ0 : 0 < θ) (hθ1 : θ < 1) (hτ : 0 < τ)
    (q : ℝ) (hq : q ∈ Set.Icc 0 1) : gate θ τ q ∈ Set.Icc 0 1 := by
  have hlt : (-θ) / τ < (1 - θ) / τ :=
    div_lt_div_of_pos_right (by linarith) hτ
  have hD : 0 < Real.sigmoid ((1 - θ) / τ) - Real.sigmoid ((-θ) / τ) := by
    have := Real.sigmoid_strictMono hlt
    linarith
  have hle0 : (-θ) / τ ≤ (q - θ) / τ :=
    div_le_div_of_nonneg_right (by linarith [hq.1]) (le_of_lt hτ)
  have hle1 : (q - θ) / τ ≤ (1 - θ) / τ :=
    div_le_div_of_nonneg_right (by linarith [hq.2]) (le_of_lt hτ)
  have hn0 : 0 ≤ Real.sigmoid ((q - θ) / τ) - Real.sigmoid ((-θ) / τ) := by
    have := Real.sigmoid_monotone hle0
    linarith
  have hn1 : Real.sigmoid ((q - θ) / τ) - Real.sigmoid ((-θ) / τ)
      ≤ Real.sigmoid ((1 - θ) / τ) - Real.sigmoid ((-θ) / τ) := by
    have := Real.sigmoid_monotone hle1
    linarith
  simp only [gate]
  exact ⟨div_nonneg hn0 (le_of_lt hD), (div_le_one hD).mpr hn1⟩

/-- The bimodal reward as a function of the gate value `s` and the outcome `c`:
the correct branch `7/10 + (4/5)·s` at `c = 1`, the wrong branch `13/10 - (5/4)·s`
otherwise. -/
noncomputable def bimodalRewardOf (s c : ℝ) : ℝ :=
  if c = 1 then 7 / 10 + 4 / 5 * s else 13 / 10 - 5 / 4 * s

/-- Correct peak corner (`s = 1`, `c = 1`): `3/2`. -/
theorem bimodalRewardOf_one_one : bimodalRewardOf 1 1 = 3 / 2 := by
  norm_num [bimodalRewardOf]

/-- Self-aware peak corner (`s = 0`, `c = 0`): `13/10`. -/
theorem bimodalRewardOf_zero_zero : bimodalRewardOf 0 0 = 13 / 10 := by
  norm_num [bimodalRewardOf]

/-- Underestimation trough corner (`s = 0`, `c = 1`): `7/10`. -/
theorem bimodalRewardOf_zero_one : bimodalRewardOf 0 1 = 7 / 10 := by
  norm_num [bimodalRewardOf]

/-- Overconfidence trough corner (`s = 1`, `c = 0`): `1/20`. -/
theorem bimodalRewardOf_one_zero : bimodalRewardOf 1 0 = 1 / 20 := by
  norm_num [bimodalRewardOf]

/-- The correct premium in closed form:
`R(1, s) - R(0, s) = (4/5 + 5/4)·s - (13/10 - 7/10)`. -/
theorem bimodal_correct_premium (s : ℝ) :
    bimodalRewardOf s 1 - bimodalRewardOf s 0 =
      (4 / 5 + 5 / 4) * s - (13 / 10 - 7 / 10) := by
  have h1 : bimodalRewardOf s 1 = 7 / 10 + 4 / 5 * s := by simp [bimodalRewardOf]
  have h0 : bimodalRewardOf s 0 = 13 / 10 - 5 / 4 * s := by simp [bimodalRewardOf]
  rw [h1, h0]
  ring

/-- The bimodal reward composed with the gate: `R(c, q) = R(c, s(q))`. -/
noncomputable def bimodalReward (θ τ : ℝ) (c q : ℝ) : ℝ :=
  bimodalRewardOf (gate θ τ q) c

end Frontier.Mechanism

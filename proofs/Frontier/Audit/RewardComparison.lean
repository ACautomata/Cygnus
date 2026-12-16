import Frontier.Layers.Protocol

/-!
# T3: static low-rate reversal under extra Brier weight

The paper-code shape with an extra Brier weight `w` is
`R_w(c, q) = 1 + c/2 - (1 + w) * (q - c)^2 / 2`.
Its expected value at the honest report `q = p` is
`1 + (p - (1 + w) * p * (1 - p)) / 2`.  Although each shape is still strictly
proper in `q`, for every `w > 0` this honest value strictly drops below its
value at `p = 0` in the low-correctness region.  This is a static
correctness-calibration monotonicity failure, not a refutation of pointwise
properness.
-/

namespace Frontier

/-- Expected Brier reward with extra weight `w` at honest confidence `q = p`. -/
def brierExtraHonest (w p : ℚ) : ℚ := 1 + (p - (1 + w) * (p * (1 - p))) / 2

/-- `Layer: static counterexample` (low-correctness monotonicity failure).

For every positive extra Brier weight, honest reporting at the interior rate
`w / (2 * (1 + w))` earns strictly less than honest reporting at rate zero.
-/
theorem audit_brier_extra_weight_static_low_rate_reversal (w : ℚ) (hw : 0 < w) :
    brierExtraHonest w 0 = 1 ∧
    brierExtraHonest w (w / (2 * (1 + w))) = 1 - w ^ 2 / (8 * (1 + w)) ∧
    brierExtraHonest w (w / (2 * (1 + w))) < brierExtraHonest w 0 := by
  have hpos : 0 < 1 + w := by linarith
  have hne : 1 + w ≠ 0 := ne_of_gt hpos
  have hdenpos : 0 < 2 * (1 + w) := by linarith
  have h2ne : 2 * (1 + w) ≠ 0 := ne_of_gt hdenpos
  have hden8pos : 0 < 8 * (1 + w) := by linarith
  have hzero : brierExtraHonest w 0 = 1 := by
    unfold brierExtraHonest
    ring
  have hcritical :
      brierExtraHonest w (w / (2 * (1 + w))) = 1 - w ^ 2 / (8 * (1 + w)) := by
    unfold brierExtraHonest
    field_simp [hne, h2ne]
    ring
  refine ⟨hzero, hcritical, ?_⟩
  rw [hzero, hcritical]
  have hsq : 0 < w ^ 2 := sq_pos_of_ne_zero (ne_of_gt hw)
  have hfrac : 0 < w ^ 2 / (8 * (1 + w)) := div_pos hsq hden8pos
  linarith

/-- Concrete witness for extra weight one, matching the report and grid. -/
theorem audit_brier_extra_weight_one_low_rate_witness :
    brierExtraHonest 1 0 = 1 ∧
    brierExtraHonest 1 (1 / 4) = 15 / 16 ∧
    brierExtraHonest 1 (1 / 4) < brierExtraHonest 1 0 := by
  norm_num [brierExtraHonest]

end Frontier

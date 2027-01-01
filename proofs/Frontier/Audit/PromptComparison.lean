import Mathlib

/-! # rubric-rlcr-st: finite prompt-comparison reporting rules: shared outcome, parse
counts, quantile index, review triggers; lexical overlap is a proxy, not semantic grounding. -/
namespace Frontier

structure PromptPair where
  outcome : ℚ
  legacyConfidence : Option ℚ
  reflectiveConfidence : Option ℚ
/-- Targets equal to the same saved outcome coincide. -/
theorem prompt_pair_shared_outcome (pair : PromptPair) (legacyTarget reflectiveTarget : ℚ)
    (hlegacy : legacyTarget = pair.outcome) (hreflective : reflectiveTarget = pair.outcome) :
    legacyTarget = reflectiveTarget := by
  rw [hlegacy, hreflective]
/-- Valid plus failed attempts partition the attempted count. -/
theorem prompt_parse_partition (attempted valid : ℕ) (hvalid : valid ≤ attempted) :
    valid + (attempted - valid) = attempted := by
  omega
def promptQuantileIndex (count numerator denominator : ℕ) : ℕ :=
  if count = 0 then 0 else numerator * (count - 1) / denominator
/-- For a nonempty sample the zero-based quantile index stays below the count. -/
theorem prompt_quantile_index_lt (count numerator denominator : ℕ)
    (hcount : count ≠ 0) (hdenominator : denominator ≠ 0) (hnumerator : numerator < denominator) :
    promptQuantileIndex count numerator denominator < count := by
  unfold promptQuantileIndex
  simp only [hcount, ↓reduceIte]
  rw [Nat.div_lt_iff_lt_mul (Nat.pos_of_ne_zero hdenominator)]
  calc numerator * (count - 1) ≤ numerator * count := Nat.mul_le_mul_left _ (Nat.sub_le _ _)
    _ < denominator * count := Nat.mul_lt_mul_of_pos_right hnumerator (Nat.pos_of_ne_zero hcount)
    _ = count * denominator := Nat.mul_comm _ _
def promptReviewTriggered (parseRegression brierRegression aurocRegression : ℚ) : Prop :=
  parseRegression > (1 : ℚ) / 10 ∨ brierRegression > (1 : ℚ) / 20 ∨
    aurocRegression > (1 : ℚ) / 10
/-- Zero parse, Brier and AUROC regressions leave the review disjunction false. -/
theorem prompt_no_regression_does_not_trigger : ¬ promptReviewTriggered 0 0 0 := by
  unfold promptReviewTriggered
  norm_num
/-- A parse-rate regression above `0.10` alone triggers review. -/
theorem prompt_parse_regression_triggers (regression : ℚ)
    (hregression : regression > (1 : ℚ) / 10) : promptReviewTriggered regression 0 0 :=
  Or.inl hregression
/-- A Brier regression above `0.05` alone triggers review. -/
theorem prompt_brier_regression_triggers (regression : ℚ)
    (hregression : regression > (1 : ℚ) / 20) : promptReviewTriggered 0 regression 0 :=
  Or.inr (Or.inl hregression)
/-- An AUROC regression above `0.10` alone triggers review. -/
theorem prompt_auroc_regression_triggers (regression : ℚ)
    (hregression : regression > (1 : ℚ) / 10) : promptReviewTriggered 0 0 regression :=
  Or.inr (Or.inr hregression)

end Frontier

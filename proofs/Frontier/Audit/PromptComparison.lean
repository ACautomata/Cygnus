import Mathlib

/-!
# rubric-rlcr-st: finite prompt-comparison reporting rules

`Layer: L3` (finite reporting algebra).

The implementation counterparts are `cygnus/evaluation/prompt_comparison.py`
and `cygnus/reward/prompt_comparison.py`. These theorems cover shared outcome
pairing, valid-sample accounting, bounded empirical length quantiles, and the
explicit review-trigger disjunction. Lexical evidence overlap is only a proxy:
this module does not identify it with semantic grounding or re-solving, and
says nothing about empirical prompt quality.
-/

namespace Frontier

/-- Two prompt responses paired to one saved solve and its fixed outcome. -/
structure PromptPair where
  outcome : ℚ
  legacyConfidence : Option ℚ
  reflectiveConfidence : Option ℚ

/-- Both paths read the identical saved correctness target. -/
theorem prompt_pair_shared_outcome (pair : PromptPair)
    (legacyTarget reflectiveTarget : ℚ)
    (hlegacy : legacyTarget = pair.outcome)
    (hreflective : reflectiveTarget = pair.outcome) :
    legacyTarget = reflectiveTarget := by
  rw [hlegacy, hreflective]

/-- Valid responses and failed responses partition the attempted responses. -/
theorem prompt_parse_partition (attempted valid : ℕ)
    (hvalid : valid ≤ attempted) :
    valid + (attempted - valid) = attempted := by
  omega

/-- The zero-based order statistic used by the length distribution. -/
def promptQuantileIndex (count numerator denominator : ℕ) : ℕ :=
  if count = 0 then 0 else numerator * (count - 1) / denominator

/-- A nonempty sample with a positive denominator has an in-range index. -/
theorem prompt_quantile_index_lt (count numerator denominator : ℕ)
    (hcount : count ≠ 0) (hdenominator : denominator ≠ 0)
    (hnumerator : numerator < denominator) :
    promptQuantileIndex count numerator denominator < count := by
  unfold promptQuantileIndex
  simp only [hcount, ↓reduceIte]
  have hpositive : 0 < count := Nat.pos_of_ne_zero hcount
  have hsubtract : count - 1 < count := Nat.sub_lt hpositive (by decide)
  have hproduct : numerator * (count - 1) < denominator * count := by
    calc
      numerator * (count - 1) ≤ numerator * count := by
        exact Nat.mul_le_mul_left numerator (Nat.sub_le count 1)
      _ < denominator * count := by
        exact Nat.mul_lt_mul_of_pos_right hnumerator hpositive
  calc
    numerator * (count - 1) / denominator < denominator * count / denominator :=
      Nat.div_lt_div_of_lt_of_dvd (Dvd.intro count rfl) hproduct
    _ = count := Nat.mul_div_cancel_left count (Nat.pos_of_ne_zero hdenominator)

/-- The three explicitly reported regressions form one review disjunction. -/
def promptReviewTriggered (parseRegression brierRegression aurocRegression : ℚ) : Prop :=
  parseRegression > (1 : ℚ) / 10 ∨ brierRegression > (1 : ℚ) / 20 ∨
    aurocRegression > (1 : ℚ) / 10

/-- No threshold is exceeded exactly at the no-regression boundary. -/
theorem prompt_no_regression_does_not_trigger :
    ¬ promptReviewTriggered 0 0 0 := by
  unfold promptReviewTriggered
  norm_num

/-- Each threshold is sufficient without consulting either other metric. -/
theorem prompt_parse_regression_triggers (regression : ℚ)
    (hregression : regression > (1 : ℚ) / 10) :
    promptReviewTriggered regression 0 0 := by
  exact Or.inl hregression

theorem prompt_brier_regression_triggers (regression : ℚ)
    (hregression : regression > (1 : ℚ) / 20) :
    promptReviewTriggered 0 regression 0 := by
  exact Or.inr (Or.inl hregression)

theorem prompt_auroc_regression_triggers (regression : ℚ)
    (hregression : regression > (1 : ℚ) / 10) :
    promptReviewTriggered 0 0 regression := by
  exact Or.inr (Or.inr hregression)

end Frontier

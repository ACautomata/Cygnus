import Mathlib

/-!
# Margin-separated Brier surrogate: calibration and accuracy incentives

`Layer: L2` (static expected-reward analysis over a fixed Bernoulli information state).

Cygnus's calibration reward (RLCR Eq. 8, `c - (c - q) ^ 2`, and its paper-code affine
form `1 + c / 2 - (c - q) ^ 2 / 2`) is a proper scoring rule with *zero* worst-case
correctness margin: a correct answer reported at `q = 0` earns the same reward as a
wrong answer reported at `q = 0`, and the honest expected value `p ^ 2` has vanishing
slope at `p = 0`.

This module studies the correctness-anchored Brier family

  `anchoredReward lam k c q = lam * c - k * (c - q) ^ 2`,

which contains the symmetric MSCR reward of arXiv:2601.07264 when `lam = 1 + beta` and
`k = beta` (see `mscr_symmetric_eq_anchored`), and the weighted Brier family
`c - (1 / lam) * (c - q) ^ 2` up to positive scaling. The main results are:

* the expected reward decomposes as `(lam - k) * p + k * p ^ 2 - k * (p - q) ^ 2`, so for
  `k > 0` calibrated reporting `q = p` is the unique maximizer at every belief `p`;
* for `0 < k < lam`, the calibrated value is strictly increasing in `p` with slope at
  least `lam - k > 0` on `[0, 1]`, and *every* correct outcome outranks *every* wrong
  outcome with margin at least `lam - k` (normalized symmetric MSCR: margin `1`);
* at `k = lam` (RLCR Eq. 8) the worst-case margin is zero and ties occur at `q = 0`;
* for `k > lam` (the direction tested by T3, adding Brier weight) the honest expected
  value has a low-rate local maximum below `p = 0`, so accuracy is reversed;
* no member of the family removes cross-policy interaction: for every `0 < k <= lam`
  there is a two-point policy with lower accuracy and strictly higher expected reward
  than the constant policy `p = 1 / 2`.

The results are static statements about expected rewards. They establish incentive
shape, not a guarantee about finite training runs or arbitrary coupled policy families.
-/

namespace Frontier

/-- `Layer: L2`. The correctness-anchored Brier surrogate
`R_{λ,k}(c, q) = λ c − k (c − q)^2`. -/
def anchoredReward (lam k c q : ℚ) : ℚ := lam * c - k * (c - q) ^ 2

/-- `Layer: L2`. Expected surrogate under `c ~ Bernoulli(p)` with reported
confidence `q`. -/
def anchoredExpected (lam k p q : ℚ) : ℚ :=
  p * anchoredReward lam k 1 q + (1 - p) * anchoredReward lam k 0 q

/-- `Layer: L2`. Honest expected value of the surrogate at belief `p` (`q = p`). -/
def anchoredHonest (lam k p : ℚ) : ℚ := anchoredExpected lam k p p

/-- `Layer: L2`. The symmetric margin-separated confidence reward (MSCR) of
arXiv:2601.07264 in its two-branch form: correct answers earn
`1 + β₁ (1 - (1 - q)^2)`, wrong answers earn `-β₂ q^2`. -/
def mscrReward (b1 b2 c q : ℚ) : ℚ :=
  c * (1 + b1 * (1 - (1 - q) ^ 2)) - (1 - c) * (b2 * q ^ 2)

/-- `Layer: L2`. Expected surrogate decomposition into an accuracy-anchored linear
term, the convex second-moment term `k p ^ 2`, and the calibration penalty
`k (p - q) ^ 2`. -/
theorem anchored_expected_decomp (lam k p q : ℚ) :
    anchoredExpected lam k p q = (lam - k) * p + k * p ^ 2 - k * (p - q) ^ 2 := by
  unfold anchoredExpected anchoredReward
  ring

/-- `Layer: L2`. Under honest reporting the calibration penalty vanishes. -/
theorem anchored_honest_value (lam k p : ℚ) :
    anchoredHonest lam k p = (lam - k) * p + k * p ^ 2 := by
  unfold anchoredHonest
  rw [anchored_expected_decomp]
  ring

/-- `Layer: L2`. The honest-value gap is exactly `k (p - q) ^ 2`. -/
theorem anchored_expected_sub_self (lam k p q : ℚ) :
    anchoredExpected lam k p p - anchoredExpected lam k p q = k * (p - q) ^ 2 := by
  rw [anchored_expected_decomp, anchored_expected_decomp]
  ring

/-- `Layer: L2`. For any `k > 0`, calibrated reporting `q = p` is the unique maximizer
of the expected surrogate for every belief `p` in `[0, 1]`. -/
theorem anchored_calibration_unique_maximum (lam k p q : ℚ) (hk : 0 < k)
    (_hp0 : 0 ≤ p) (_hp1 : p ≤ 1) (_hq0 : 0 ≤ q) (_hq1 : q ≤ 1) :
    anchoredExpected lam k p q ≤ anchoredExpected lam k p p ∧
      (q ≠ p → anchoredExpected lam k p q < anchoredExpected lam k p p) := by
  have hdiff := anchored_expected_sub_self lam k p q
  have hsq : 0 ≤ k * (p - q) ^ 2 := mul_nonneg (le_of_lt hk) (sq_nonneg (p - q))
  constructor
  · linarith
  · intro hne
    have hpos : 0 < k * (p - q) ^ 2 :=
      mul_pos hk (sq_pos_of_ne_zero (sub_ne_zero.mpr (Ne.symm hne)))
    linarith

/-- `Layer: L2`. Under `0 < k < lam`, the honest expected value is strictly increasing
in belief `p` on `[0, 1]`, with average slope at least `lam - k > 0` on every
subinterval. This is the strict accuracy incentive that RLCR Eq. 8 (`k = lam`) lacks at
`p -> 0`. -/
theorem anchored_strict_correctness_incentive (lam k p1 p2 : ℚ)
    (hk : 0 < k) (hkl : k < lam) (hp10 : 0 ≤ p1) (hp12 : p1 < p2) (_hp21 : p2 ≤ 1) :
    anchoredHonest lam k p2 - anchoredHonest lam k p1 =
        (p2 - p1) * ((lam - k) + k * (p1 + p2)) ∧
      anchoredHonest lam k p1 < anchoredHonest lam k p2 ∧
      (lam - k) * (p2 - p1) ≤ anchoredHonest lam k p2 - anchoredHonest lam k p1 := by
  have hdiff : anchoredHonest lam k p2 - anchoredHonest lam k p1 =
      (p2 - p1) * ((lam - k) + k * (p1 + p2)) := by
    rw [anchored_honest_value, anchored_honest_value]
    ring
  have hgap : 0 < lam - k := sub_pos.mpr hkl
  have hd : 0 < p2 - p1 := sub_pos.mpr hp12
  have hsum : 0 ≤ p1 + p2 := by linarith
  have hpos : 0 < (p2 - p1) * ((lam - k) + k * (p1 + p2)) := by
    have hkterm : 0 ≤ k * (p1 + p2) := mul_nonneg (le_of_lt hk) hsum
    exact mul_pos hd (by linarith)
  refine ⟨hdiff, ?_, ?_⟩
  · rw [← hdiff] at hpos
    exact sub_pos.mp hpos
  · have hkterm : 0 ≤ k * (p1 + p2) := mul_nonneg (le_of_lt hk) hsum
    have hle : lam - k ≤ (lam - k) + k * (p1 + p2) := by linarith
    calc (lam - k) * (p2 - p1) ≤ ((lam - k) + k * (p1 + p2)) * (p2 - p1) :=
          mul_le_mul_of_nonneg_right hle (le_of_lt hd)
      _ = (p2 - p1) * ((lam - k) + k * (p1 + p2)) := by ring
      _ = anchoredHonest lam k p2 - anchoredHonest lam k p1 := hdiff.symm

/-- `Layer: L2`. Lower bound on the reward of a correct outcome with any reported
confidence in `[0, 1]`: `R(1, q) >= lam - k`. -/
theorem anchored_correct_lower_bound (lam k q : ℚ) (hk : 0 ≤ k)
    (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    lam - k ≤ anchoredReward lam k 1 q := by
  unfold anchoredReward
  have hq10 : 0 ≤ 1 - q := by linarith
  have hsq : (1 - q) ^ 2 ≤ 1 := by
    have hmul : (1 - q) * (1 - q) ≤ (1 - q) * 1 :=
      mul_le_mul_of_nonneg_left (by linarith : 1 - q ≤ (1 : ℚ)) hq10
    nlinarith
  have hkmul : k * (1 - q) ^ 2 ≤ k * 1 := mul_le_mul_of_nonneg_left hsq hk
  linarith

/-- `Layer: L2`. Upper bound on the reward of a wrong outcome: `R(0, q) <= 0`. -/
theorem anchored_wrong_upper_bound (lam k q : ℚ) (hk : 0 ≤ k) :
    anchoredReward lam k 0 q ≤ 0 := by
  unfold anchoredReward
  have hsq : 0 ≤ k * (0 - q) ^ 2 := mul_nonneg hk (sq_nonneg (0 - q))
  linarith

/-- `Layer: L2`. Strict correctness margin: for `0 < k < lam`, every correct outcome
outranks every wrong outcome by at least `lam - k > 0`, and in particular strictly.
With `lam = 1 + beta`, `k = beta` the margin is exactly `1` for every `beta > 0`. -/
theorem anchored_strict_reward_margin (lam k q1 q2 : ℚ)
    (hk : 0 < k) (hkl : k < lam) (hq10 : 0 ≤ q1) (hq11 : q1 ≤ 1) :
    anchoredReward lam k 0 q2 + (lam - k) ≤ anchoredReward lam k 1 q1 ∧
      anchoredReward lam k 0 q2 < anchoredReward lam k 1 q1 := by
  have hlow := anchored_correct_lower_bound lam k q1 (le_of_lt hk) hq10 hq11
  have hup := anchored_wrong_upper_bound lam k q2 (le_of_lt hk)
  have hgap : 0 < lam - k := sub_pos.mpr hkl
  constructor <;> linarith

/-- `Layer: L2`. Low-rate reversal when the Brier weight exceeds the correctness
weight (`k > lam > 0`): the honest expected value at the interior belief
`p* = (k - lam) / (2 k)` is strictly below its value at `p = 0`. -/
theorem anchored_extra_brier_low_rate_reversal (lam k : ℚ) (hlam : 0 < lam)
    (hlk : lam < k) :
    anchoredHonest lam k 0 = 0 ∧
      anchoredHonest lam k ((k - lam) / (2 * k)) =
        - (k - lam) ^ 2 / (4 * k) ∧
      anchoredHonest lam k ((k - lam) / (2 * k)) < anchoredHonest lam k 0 := by
  have hk : 0 < k := lt_trans hlam hlk
  have h0 : anchoredHonest lam k 0 = 0 := by
    rw [anchored_honest_value]
    ring
  have hstar : anchoredHonest lam k ((k - lam) / (2 * k)) =
      - (k - lam) ^ 2 / (4 * k) := by
    rw [anchored_honest_value]
    field_simp
    ring
  refine ⟨h0, hstar, ?_⟩
  rw [hstar, h0]
  have hnum : 0 < (k - lam) ^ 2 :=
    sq_pos_of_ne_zero (sub_ne_zero.mpr (ne_of_gt hlk))
  have hden : 0 < 4 * k := by positivity
  have hpos : 0 < (k - lam) ^ 2 / (4 * k) := div_pos hnum hden
  have hneg : -((k - lam) ^ 2 / (4 * k)) < 0 := neg_lt_zero.mpr hpos
  have heq : - (k - lam) ^ 2 / (4 * k) = -((k - lam) ^ 2 / (4 * k)) := by ring
  rw [heq]
  exact hneg

/-- `Layer: L2`. RLCR Eq. 8 (`lam = k = 1`) has zero correctness margin: a correct
answer at `q = 0` ties a wrong answer at `q = 0`, and the honest expected value is
`p ^ 2`, whose slope vanishes at `p = 0`. -/
theorem brier_one_margin_tie_witness :
    anchoredReward 1 1 1 0 = 0 ∧ anchoredReward 1 1 0 0 = 0 ∧
      anchoredHonest 1 1 0 = 0 ∧ anchoredHonest 1 1 (1 / 2) = 1 / 4 := by
  simp only [anchoredReward, anchoredHonest, anchoredExpected]
  norm_num

/-- `Layer: L2`. The symmetric margin-separated confidence reward (MSCR, β₁ = β₂ = β)
of arXiv:2601.07264 equals the anchored family with `lam = 1 + beta`, `k = beta`. -/
theorem mscr_symmetric_eq_anchored (b c q : ℚ) (hc : c = 0 ∨ c = 1) :
    mscrReward b b c q = anchoredReward (1 + b) b c q := by
  rcases hc with rfl | rfl <;> unfold mscrReward anchoredReward <;> ring

/-- `Layer: L2`. No anchored surrogate removes cross-policy coupling: for every
`0 < k <= lam` there is a two-point policy `A` whose success probability is
`a = 1 / 2 - k / (8 lam) < 1 / 2` (lower accuracy than the constant policy `B` with
`p = 1 / 2`) yet whose expected honest reward `a * lam` is strictly larger than `B`'s
`(lam - k) / 2 + k / 4`. Correctness incentive is pointwise, not a ranking guarantee
between arbitrary joint policy families. -/
theorem anchored_joint_policy_accuracy_inversion_witness (lam k : ℚ)
    (hk : 0 < k) (hkl : k ≤ lam) :
    0 ≤ 1 / 2 - k / (8 * lam) ∧
      1 / 2 - k / (8 * lam) < 1 / 2 ∧
      (lam - k) * (1 / 2) + k * (1 / 2) ^ 2 <
        (1 / 2 - k / (8 * lam)) * lam := by
  have hlam : 0 < lam := lt_of_lt_of_le hk hkl
  have h8 : 0 < 8 * lam := by positivity
  have hfrac_le : k / (8 * lam) ≤ 1 / 8 := by
    rw [div_le_div_iff₀ h8 (by norm_num : (0 : ℚ) < 8)]
    nlinarith
  refine ⟨?_, ?_, ?_⟩
  · linarith
  · have hpos : 0 < k / (8 * lam) := div_pos hk h8
    linarith
  · have hrewrite : (1 / 2 - k / (8 * lam)) * lam = lam / 2 - k / 8 := by
      field_simp
    rw [hrewrite]
    nlinarith

/-- `Layer: L2`. In the Cygnus paper-code parameterization with extra Brier weight
`w`, `1 + anchoredReward (1 / 2) ((1 + w) / 2)` is the reward
`1 + c / 2 - ((1 + w) / 2) (c - q)^2`; its correctness margin at `q = 0` is positive
exactly when `w < 0` (reducing Brier weight), zero at `w = 0` (paper reward), and
negative for `w > 0` (the direction tested by T3). -/
theorem paper_code_extra_brier_margin (w : ℚ) :
    1 + anchoredReward (1 / 2) ((1 + w) / 2) 1 0 = 1 - w / 2 ∧
      1 + anchoredReward (1 / 2) ((1 + w) / 2) 0 0 = 1 ∧
      (1 < 1 - w / 2 ↔ w < 0) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold anchoredReward
    ring
  · unfold anchoredReward
    ring
  · constructor <;> intro h <;> linarith

end Frontier

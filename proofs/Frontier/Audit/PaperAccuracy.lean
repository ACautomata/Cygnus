import Mathlib

/-!
# RLCR Theorem 1: common static optima, not a post-training accuracy bound

`Layer: L2` (static expected-reward analysis over a fixed candidate family).

This module uses the paper's Eq. 8 directly, rather than the affine implementation
reward `Frontier.rewardOf`. A `PaperCandidate` packages a Bernoulli success probability
`p`, a reported confidence `q`, and proofs that both lie in `[0, 1]`. The candidate
family is fixed: there is no parameter update, sampling dynamics, GRPO normalization,
convergence, or training-run comparison in these definitions.

The main results are:

* the expected RLCR reward is `p ^ 2 - (p - q) ^ 2`;
* calibrated confidence (`q = p`) is its unique maximizer and yields value `p ^ 2`;
* on a finite candidate family, calibrated RLCR and binary RLVR have exactly the same
  maximizing candidates, and any two such maximizers have the same success probability;
* without calibrated confidence, the expected-reward ordering can strictly favor the
  candidate with lower success probability.

Thus the theorem gives equality of static optimal correctness, not a strict accuracy
advantage and not a guarantee about two finite training runs.
-/

namespace Frontier

/-- `Layer: L2`. A fixed prediction with Bernoulli success probability `p` and reported
confidence `q`; both parameters are constrained to the unit interval. -/
structure PaperCandidate where
  p : ℚ
  q : ℚ
  p_nonneg : 0 ≤ p
  p_le_one : p ≤ 1
  q_nonneg : 0 ≤ q
  q_le_one : q ≤ 1

/-- `Layer: L2`. The calibrated-reporting premise of Theorem 1, part 2. -/
def PaperCalibrated (a : PaperCandidate) : Prop := a.q = a.p

/-- `Layer: L2`. Expected value of the paper's Eq. 8,
`c - (q - c) ^ 2`, under `c ~ Bernoulli(p)`. -/
def paperExpectedRLCR (p q : ℚ) : ℚ :=
  p * (1 - (q - 1) ^ 2) + (1 - p) * (-q ^ 2)

/-- `Layer: L2`. Expected binary correctness reward under the same Bernoulli law. -/
def paperExpectedRLVR (p : ℚ) : ℚ := p

/-- `Layer: L2`. The expected Eq. 8 reward decomposes into calibrated value `p ^ 2`
minus the squared confidence-reporting error. -/
theorem paper_expected_rlcr_eq (p q : ℚ) :
    paperExpectedRLCR p q = p ^ 2 - (p - q) ^ 2 := by
  unfold paperExpectedRLCR
  ring

/-- `Layer: L2`. For a fixed Bernoulli prediction, calibrated reporting uniquely
maximizes expected Eq. 8 reward among confidences in `[0, 1]`. -/
theorem paper_calibration_unique_maximum (p q : ℚ)
    (_hp0 : 0 ≤ p) (_hp1 : p ≤ 1) (_hq0 : 0 ≤ q) (_hq1 : q ≤ 1) :
    paperExpectedRLCR p q ≤ paperExpectedRLCR p p ∧
      (q ≠ p → paperExpectedRLCR p q < paperExpectedRLCR p p) := by
  rw [paper_expected_rlcr_eq, paper_expected_rlcr_eq]
  have hsq : 0 ≤ (p - q) ^ 2 := sq_nonneg (p - q)
  constructor
  · simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
      sub_zero]
    exact sub_le_self _ hsq
  · intro hne
    have hpos : 0 < (p - q) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr (Ne.symm hne))
    simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
      sub_zero]
    linarith

/-- `Layer: L2`. Under calibrated reporting, expected Eq. 8 reward is exactly `p ^ 2`;
the expected RLVR reward is `p`. -/
theorem paper_calibrated_rlcr_eq_sq (p : ℚ) :
    paperExpectedRLCR p p = p ^ 2 := by
  rw [paper_expected_rlcr_eq]
  ring

/-- `Layer: L2`. On any fixed finite candidate family with calibrated confidence, a
candidate maximizes expected RLCR reward exactly when it maximizes expected RLVR reward.
This is equality of optimal sets, not strict improvement of one objective's optimum. -/
theorem paper_rlcr_opt_iff_rlvr_opt {n : ℕ} (a : Fin n → PaperCandidate)
    (hcal : ∀ k, PaperCalibrated (a k)) (i : Fin n) :
    (∀ j, paperExpectedRLCR (a j).p (a j).q ≤ paperExpectedRLCR (a i).p (a i).q) ↔
      (∀ j, paperExpectedRLVR (a j).p ≤ paperExpectedRLVR (a i).p) := by
  constructor
  · intro h j
    have hj := h j
    rw [hcal j, hcal i, paper_calibrated_rlcr_eq_sq, paper_calibrated_rlcr_eq_sq] at hj
    unfold paperExpectedRLVR
    nlinarith [sq_nonneg ((a i).p - (a j).p), (a i).p_nonneg, (a j).p_nonneg]
  · intro h j
    have hj := h j
    unfold paperExpectedRLVR at hj
    rw [hcal j, hcal i, paper_calibrated_rlcr_eq_sq, paper_calibrated_rlcr_eq_sq]
    nlinarith [sq_nonneg ((a i).p - (a j).p), (a i).p_nonneg, (a j).p_nonneg]

/-- `Layer: L2`. Any calibrated RLCR maximizer and any RLVR maximizer over the same
finite family have identical expected correctness. Neither is strictly more accurate. -/
theorem paper_optimal_accuracy_eq {n : ℕ} (a : Fin n → PaperCandidate)
    (hcal : ∀ k, PaperCalibrated (a k)) (i j : Fin n)
    (hrlcr : ∀ k, paperExpectedRLCR (a k).p (a k).q ≤
      paperExpectedRLCR (a i).p (a i).q)
    (hrlvr : ∀ k, paperExpectedRLVR (a k).p ≤ paperExpectedRLVR (a j).p) :
    (a i).p = (a j).p := by
  have hi := (paper_rlcr_opt_iff_rlvr_opt a hcal i).mp hrlcr
  have hj := (paper_rlcr_opt_iff_rlvr_opt a hcal j).mpr hrlvr
  exact le_antisymm (hrlvr i) (hi j)

/-- `Layer: L2`. Dropping only the calibrated-reporting premise permits a strict
reversal: the candidate favored by expected Eq. 8 reward can have lower Bernoulli
success probability. Both witnesses have valid probabilities and confidences in
`[0, 1]`; the lower-accuracy candidate is calibrated, while the other reports `q = 0`. -/
theorem paper_uncalibrated_lower_accuracy_witness :
    ∃ a b : PaperCandidate,
      paperExpectedRLCR b.p b.q > paperExpectedRLCR a.p a.q ∧ b.p < a.p := by
  let a : PaperCandidate := {
    p := 3 / 5
    q := 0
    p_nonneg := by norm_num
    p_le_one := by norm_num
    q_nonneg := by norm_num
    q_le_one := by norm_num
  }
  let b : PaperCandidate := {
    p := 1 / 2
    q := 1 / 2
    p_nonneg := by norm_num
    p_le_one := by norm_num
    q_nonneg := by norm_num
    q_le_one := by norm_num
  }
  refine ⟨a, b, ?_, ?_⟩
  · dsimp [a, b]
    unfold paperExpectedRLCR
    norm_num
  · dsimp [a, b]
    norm_num

end Frontier

import Frontier.Layers.Protocol

/-!
# Paper-shape Bayes act (L1)

`Layer: L2` (protocol/mechanism level).

Every statement in this file is a protocol/mechanism-level fact (协议事实). The expected
reward below is built from `Frontier.rewardOf`: the correctness indicator `c` takes the
values `0` and `1` with weights `1 - p` and `p`, where `p` is the true probability of
being correct given the information state, and `q` is the reported confidence.

L1 of spec #89: for the paper reward shape the Bayes act is the probability estimate,
`q* = p`. The expected reward is maximized at `q = p`, and strictly smaller at every
`q ≠ p`. This is the formalization of why the paper shape necessarily collapses to a
single peak; it is the reference point against which the bimodal shape's Bayes act (a
decision at the endpoints) is compared.

Formalization boundary: `p` and `q` are rationals in `[0, 1]`; the expectation is the
explicit two-point weighted average over `c ∈ {0, 1}`, not a measure-theoretic integral.
The statements make no uniqueness claim beyond `q = p` being a maximizer and every other
`q` being strictly worse.
-/

namespace Frontier.Mechanism

/-- `Layer: L2` (protocol fact: 协议事实).

Expected reward of one format-valid attempt whose true correctness probability at the
information state is `p ∈ [0, 1]` and whose reported confidence is `q ∈ [0, 1]`: the
average of `rewardOf true c q` over `c ∈ {0, 1}`, weighted by `p` and `1 - p`. -/
def expectedReward (p q : ℚ) : ℚ :=
  p * rewardOf true 1 q + (1 - p) * rewardOf true 0 q

/-- `Layer: L2` (protocol fact: 协议事实).

Closed form of the expected reward:
`E(p, q) = 1/2 + p/2 + (1 - (p * (1 - q)^2 + (1 - p) * q^2)) / 2`.
The bracket is the expected Brier-style penalty: the squared error `(1 - q)^2` of a
correct attempt weighted by `p`, plus the squared error `q^2` of an incorrect attempt
weighted by `1 - p`. -/
theorem expectedReward_closed_form (p q : ℚ) :
    expectedReward p q = 1 / 2 + p / 2 + (1 - (p * (1 - q) ^ 2 + (1 - p) * q ^ 2)) / 2 := by
  simp only [expectedReward, rewardOf_true]
  ring

/-- `Layer: L2` (protocol fact: 协议事实).

Reporting the true probability dominates reporting `q`: the gain is exactly the squared
estimation error `E(p, p) - E(p, q) = (q - p)^2 / 2`. -/
theorem expectedReward_sub_self (p q : ℚ) :
    expectedReward p p - expectedReward p q = (q - p) ^ 2 / 2 := by
  simp only [expectedReward, rewardOf_true]
  ring

/-- `Layer: L2` (protocol fact: 协议事实).

L1 (maximizer): for `p, q ∈ [0, 1]` the paper shape's expected reward is maximized at the
true probability `q = p`.

The interval premises scope the statement to probabilities. They are not consumed by the
proof — by `expectedReward_sub_self` the inequality holds for every pair of rationals — so
they carry a leading underscore rather than being dropped from the statement. -/
theorem mech_bayes_act_paper_le (p q : ℚ) (_hp0 : 0 ≤ p) (_hp1 : p ≤ 1)
    (_hq0 : 0 ≤ q) (_hq1 : q ≤ 1) : expectedReward p q ≤ expectedReward p p := by
  have h := expectedReward_sub_self p q
  have hs : 0 ≤ (q - p) ^ 2 := sq_nonneg (q - p)
  linarith [h, hs]

/-- `Layer: L2` (protocol fact: 协议事实).

L1 (strictness): for `p, q ∈ [0, 1]` with `q ≠ p`, reporting anything other than the true
probability earns strictly less expected reward than reporting it.

The interval premises scope the statement to probabilities; the strict inequality itself
holds for every pair of distinct rationals (`expectedReward_sub_self`), so they carry a
leading underscore rather than being dropped from the statement. -/
theorem mech_bayes_act_paper_lt (p q : ℚ) (_hp0 : 0 ≤ p) (_hp1 : p ≤ 1)
    (_hq0 : 0 ≤ q) (_hq1 : q ≤ 1) (hne : q ≠ p) :
    expectedReward p q < expectedReward p p := by
  have h := expectedReward_sub_self p q
  have hs : 0 < (q - p) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  linarith [h, hs]

end Frontier.Mechanism

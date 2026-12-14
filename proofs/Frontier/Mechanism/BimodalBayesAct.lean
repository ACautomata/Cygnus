import Frontier.Mechanism.Bimodal

/-!
# Bimodal-shape Bayes act: the optimum is a decision at the corners (L2)

`Layer: L2` (protocol/mechanism level; the algebra is carried in `ℝ`).

This module delivers **L2** of spec #89 on top of the bimodal reward
`bimodalRewardOf` of `Frontier/Mechanism/Bimodal.lean`.

Fix an information state whose true probability of being correct is `p ∈ [0, 1]`, and let
`q ∈ [0, 1]` be the reported confidence. The expected reward is the two-point weighted
average

`E(p, q) = p · R(1, q) + (1 − p) · R(0, q)`,

where `R(c, q) = bimodalRewardOf (s(q)) c` for the confidence gate `s(q) = gate θ τ q`.
Writing the expectation directly in terms of the gate value,

`expectedBimodalOfS p s = p · R(1, s) + (1 − p) · R(0, s)`
`                        = (7/10 · p + 13/10 · (1 − p)) + s · (4/5 · p − 5/4 · (1 − p))`.

Rows delivered here:

* **Endpoint optimum** — `expectedBimodalOfS p s` is affine in `s`, hence on `s ∈ [0, 1]`
  it is at most `max (expectedBimodalOfS p 0) (expectedBimodalOfS p 1)`. No claim about an
  interior maximum is made: the shape is linear in the gate value, so the maximum is
  attained at a corner.
* **Decision threshold** — `expectedBimodalOfS p 1 > expectedBimodalOfS p 0` holds exactly
  when `p > p* = D_w / (D_c + D_w) = (5/4) / (4/5 + 5/4) = 25/41 ≈ 0.6098` (the spec's
  `1.25 / 2.05` is the same rational). Together with the endpoint optimum
  this says the Bayes act is a decision: report `q = 1` iff `p > p*`.
* **Smoothing does not change the optimum** — the two statements above hold for every
  `θ ∈ (0, 1)` and every `τ > 0`; neither the optimal action nor the threshold depends on
  `θ` or `τ`. `τ` only changes the width of the transition band.
* **`p* + s* = 1` iff the peaks are equal** — a two-way condition, not an identity. In the
  shipped configuration `p* + s* = 25/41 + 12/41 = 37/41 ≈ 0.9024 ≠ 1` because the correct
  peak `3/2` and the self-aware peak `13/10` differ. The parameterized family
  `bimodalRewardOfPeaks` (free peaks, fixed troughs) carries the general statement:
  `peakDecisionThreshold + peakGateThreshold = 1 ↔ peakC = peakW`.
* **Numerical instances** — `p* = 25/41 ≈ 0.6098`, `s* = 12/41 ≈ 0.2927`,
  `p* + s* = 37/41 ≈ 0.9024`, pinned by `norm_num`.

## Formalization boundary

* `p`, `q` and the gate value `s` are real numbers; the expectation is the explicit
  two-point weighted average over `c ∈ {0, 1}`, not a measure-theoretic integral. The
  interval restrictions `p, q ∈ [0, 1]` scope the statements to probabilities; the
  algebraic facts themselves hold for all reals (the endpoint-optimum proof only uses
  `s ∈ [0, 1]`).
* The outcome argument `c` of `bimodalRewardOf` is meaningful only for `c ∈ {0, 1}`; the
  expected reward only ever evaluates it at `0` and `1`.
* The gate value of the harm-zone boundary `s* = 12/41` is restated here as the named
  constant `bimodalPremiumZeroGate`; the confidence `q ≈ 0.353` solving `s(q) = 12/41` is
  the subject of `Frontier/Mechanism/Bimodal.lean` and is not restated.
* The parameterized family `bimodalRewardOfPeaks` fixes both troughs
  (`7/10`, `1/20`) and lets both peaks vary. With `peakC = correctPeak` and
  `peakW = selfAwarePeak` it coincides definitionally with `bimodalRewardOf` (proved as
  `bimodalRewardOfPeaks_config`). This is the family in which the two-way `p* + s* = 1`
  condition is stated; it is not part of the shipped reward.
-/

namespace Frontier.Mechanism

/-! ## Expected reward as a function of the gate value -/

/-- `Layer: L2` (protocol fact: 协议事实).

Expected bimodal reward at gate value `s`, for an information state whose true probability
of being correct is `p`: the two-point weighted average
`p · bimodalRewardOf s 1 + (1 − p) · bimodalRewardOf s 0`.

Building the expectation from the gate value rather than from `q` keeps the algebra linear
in one variable; `expectedBimodalReward` below substitutes `s = gate θ τ q`. -/
noncomputable def expectedBimodalOfS (p s : ℝ) : ℝ :=
  p * bimodalRewardOf s 1 + (1 - p) * bimodalRewardOf s 0

/-- `Layer: L2` (protocol fact: 协议事实).

Expected bimodal reward as reported: `expectedBimodalReward θ τ p q` is the gate-composed
expectation `expectedBimodalOfS p (gate θ τ q)`. -/
noncomputable def expectedBimodalReward (θ τ p q : ℝ) : ℝ :=
  expectedBimodalOfS p (gate θ τ q)

/-- `Layer: L2` (protocol fact: 协议事实).

The expected reward written with the gate-composed reward `bimodalReward`, matching the
definition used throughout spec #89:
`E = p · bimodalReward θ τ 1 q + (1 − p) · bimodalReward θ τ 0 q`. -/
theorem expectedBimodalReward_eq (θ τ p q : ℝ) :
    expectedBimodalReward θ τ p q =
      p * bimodalReward θ τ 1 q + (1 - p) * bimodalReward θ τ 0 q := by
  rfl

/-- `Layer: L2` (protocol fact: 协议事实).

The decision threshold `p* = D_w / (D_c + D_w)` of the shipped configuration, exactly
`25/41 ≈ 0.6098`. Above it, fully confident reporting (`q = 1`) is the Bayes act; at or
below it, fully unsure reporting (`q = 0`) is. -/
noncomputable def bimodalDecisionThreshold : ℝ := 25 / 41

/-- `Layer: L2` (protocol fact: 协议事实).

The gate value at which the two branches cross, `s* = (self-aware peak − underestimation
trough) / (D_c + D_w)`, exactly `12/41 ≈ 0.2927`. This restates the premium zero of
`Frontier/Mechanism/Bimodal.lean` under a name used by the `p* + s*` condition. -/
noncomputable def bimodalPremiumZeroGate : ℝ := 12 / 41

/-! ## The affine expectation (L2) -/

/-- `Layer: L2` (L2, affine form). The expected bimodal reward is affine in the gate value:

`E(p, s) = (7/10 · p + 13/10 · (1 − p)) + s · (4/5 · p − 5/4 · (1 − p))`.

The constant term is the expected trough value at `s = 0`; the slope is the expected
per-unit-gate premium `D_c · p − D_w · (1 − p)`. -/
theorem expectedBimodalOfS_affine (p s : ℝ) :
    expectedBimodalOfS p s =
      (7 / 10 * p + 13 / 10 * (1 - p)) + s * (4 / 5 * p - 5 / 4 * (1 - p)) := by
  simp only [expectedBimodalOfS, bimodalRewardOf_correct, bimodalRewardOf_incorrect]
  ring

/-- `Layer: L2` (auxiliary). The expectation at an interior gate value is the convex
combination of its two endpoint values:
`E(p, s) = (1 − s) · E(p, 0) + s · E(p, 1)`. -/
theorem expectedBimodalOfS_eq_combination (p s : ℝ) :
    expectedBimodalOfS p s =
      (1 - s) * expectedBimodalOfS p 0 + s * expectedBimodalOfS p 1 := by
  simp only [expectedBimodalOfS, bimodalRewardOf_correct, bimodalRewardOf_incorrect]
  ring

/-- `Layer: L2` (auxiliary). The expected-reward difference between the two endpoints is
`E(p, 1) − E(p, 0) = (D_c + D_w) · p − D_w`. -/
theorem expectedBimodalOfS_one_sub_zero (p : ℝ) :
    expectedBimodalOfS p 1 - expectedBimodalOfS p 0 =
      (correctPremium + wrongPenalty) * p - wrongPenalty := by
  simp only [expectedBimodalOfS, bimodalRewardOf_correct, bimodalRewardOf_incorrect]
  unfold correctPremium wrongPenalty
  ring

/-- `Layer: L2` (L2, endpoint optimum). For `s ∈ [0, 1]` the expected reward is at most
the better of its two endpoint values: the optimum is attained at a corner. The statement
is `≤ max`, not an interior-maximizer claim: the expectation is affine in `s`. -/
theorem expectedBimodalOfS_le_max_endpoints (p s : ℝ) (hs0 : 0 ≤ s) (hs1 : s ≤ 1) :
    expectedBimodalOfS p s ≤ max (expectedBimodalOfS p 0) (expectedBimodalOfS p 1) := by
  have hcomb := expectedBimodalOfS_eq_combination p s
  have h0 : 0 ≤ 1 - s := by linarith
  have h1 : 0 ≤ s := hs0
  have hmax0 : expectedBimodalOfS p 0 ≤
      max (expectedBimodalOfS p 0) (expectedBimodalOfS p 1) := le_max_left _ _
  have hmax1 : expectedBimodalOfS p 1 ≤
      max (expectedBimodalOfS p 0) (expectedBimodalOfS p 1) := le_max_right _ _
  have hle0 := mul_le_mul_of_nonneg_left hmax0 h0
  have hle1 := mul_le_mul_of_nonneg_left hmax1 h1
  calc expectedBimodalOfS p s
      = (1 - s) * expectedBimodalOfS p 0 + s * expectedBimodalOfS p 1 := hcomb
    _ ≤ (1 - s) * max (expectedBimodalOfS p 0) (expectedBimodalOfS p 1) +
          s * max (expectedBimodalOfS p 0) (expectedBimodalOfS p 1) := by linarith
    _ = max (expectedBimodalOfS p 0) (expectedBimodalOfS p 1) := by ring

/-- `Layer: L2` (L2, decision threshold). Fully confident reporting beats fully unsure
reporting exactly when `p > p*`: `E(p, 1) > E(p, 0) ↔ p > bimodalDecisionThreshold`, with
`bimodalDecisionThreshold = 25/41 ≈ 0.6098`. -/
theorem expectedBimodalOfS_one_gt_zero_iff (p : ℝ) :
    expectedBimodalOfS p 1 > expectedBimodalOfS p 0 ↔ p > bimodalDecisionThreshold := by
  have h := expectedBimodalOfS_one_sub_zero p
  unfold correctPremium wrongPenalty at h
  have h25 : bimodalDecisionThreshold = 25 / 41 := by
    unfold bimodalDecisionThreshold; norm_num
  rw [h25]
  constructor <;> intro hp <;> linarith

/-- `Layer: L2` (L2, Bayes act). Above the threshold, `s = 1` dominates every gate value:
the Bayes act is the decision to report full confidence. -/
theorem expectedBimodalOfS_le_one_of_threshold (p s : ℝ) (hs0 : 0 ≤ s) (hs1 : s ≤ 1)
    (hp : p > bimodalDecisionThreshold) :
    expectedBimodalOfS p s ≤ expectedBimodalOfS p 1 := by
  have hle := expectedBimodalOfS_le_max_endpoints p s hs0 hs1
  have hgt := (expectedBimodalOfS_one_gt_zero_iff p).mpr hp
  have hmax : max (expectedBimodalOfS p 0) (expectedBimodalOfS p 1) =
      expectedBimodalOfS p 1 := max_eq_right (le_of_lt hgt)
  linarith [hle, hmax]

/-- `Layer: L2` (L2, Bayes act, converse direction). At or below the threshold, `s = 0`
dominates every gate value: the Bayes act is the decision to report full uncertainty. -/
theorem expectedBimodalOfS_le_zero_of_le_threshold (p s : ℝ) (hs0 : 0 ≤ s) (hs1 : s ≤ 1)
    (hp : p ≤ bimodalDecisionThreshold) :
    expectedBimodalOfS p s ≤ expectedBimodalOfS p 0 := by
  have hle := expectedBimodalOfS_le_max_endpoints p s hs0 hs1
  have hnot : ¬ expectedBimodalOfS p 1 > expectedBimodalOfS p 0 :=
    fun h => (not_lt.mpr hp) ((expectedBimodalOfS_one_gt_zero_iff p).mp h)
  have h21 : expectedBimodalOfS p 1 ≤ expectedBimodalOfS p 0 := not_lt.mp hnot
  have hmax : max (expectedBimodalOfS p 0) (expectedBimodalOfS p 1) =
      expectedBimodalOfS p 0 := max_eq_left h21
  linarith [hle, hmax]

/-! ## Smoothing does not change the optimum (L2) -/

/-- `Layer: L2` (L2, τ-independence: endpoint optimum). For every `θ ∈ (0, 1)` and every
`τ > 0`, the gate-composed expected reward is at most the better endpoint value. The gate
maps `[0, 1]` into `[0, 1]` and `s(0) = 0`, `s(1) = 1` exactly, so the conclusion is the
gate-free endpoint statement. -/
theorem mech_bayes_act_bimodal_endpoint_max (θ τ : ℝ) (hθ0 : 0 < θ) (hθ1 : θ < 1)
    (hτ : 0 < τ) (p q : ℝ) (_hp0 : 0 ≤ p) (_hp1 : p ≤ 1) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    expectedBimodalReward θ τ p q ≤
      max (expectedBimodalReward θ τ p 0) (expectedBimodalReward θ τ p 1) := by
  have hmem : gate θ τ q ∈ Set.Icc (0 : ℝ) 1 :=
    gate_mem_unit θ τ hθ0 hθ1 hτ q ⟨hq0, hq1⟩
  have h := expectedBimodalOfS_le_max_endpoints p (gate θ τ q) hmem.1 hmem.2
  simpa only [expectedBimodalReward, gate_zero θ τ, gate_one θ τ (ne_of_gt hτ)] using h

/-- `Layer: L2` (L2, τ-independence: decision threshold). For every `θ ∈ (0, 1)` and every
`τ > 0`, fully confident reporting beats fully unsure reporting exactly when
`p > p*`. The gate's endpoints are exact (`s(0) = 0`, `s(1) = 1`) for every `θ` and every
`τ ≠ 0`, so the threshold carries no `θ` or `τ` dependence. -/
theorem mech_bayes_act_bimodal_threshold (θ τ : ℝ) (_hθ0 : 0 < θ) (_hθ1 : θ < 1)
    (hτ : 0 < τ) (p : ℝ) :
    expectedBimodalReward θ τ p 1 > expectedBimodalReward θ τ p 0 ↔
      p > bimodalDecisionThreshold := by
  simpa only [expectedBimodalReward, gate_zero θ τ, gate_one θ τ (ne_of_gt hτ)]
    using expectedBimodalOfS_one_gt_zero_iff p

/-! ## `p* + s* = 1` as a two-way condition (L2) -/

/-- `Layer: L2` (L2, numerical instance). The exact value `p* = 25/41`. -/
theorem bimodalDecisionThreshold_eq :
    bimodalDecisionThreshold = 25 / 41 := by
  unfold bimodalDecisionThreshold
  norm_num

/-- `Layer: L2` (L2, numerical instance). The exact value `s* = 12/41`. -/
theorem bimodalPremiumZeroGate_eq :
    bimodalPremiumZeroGate = 12 / 41 := by
  unfold bimodalPremiumZeroGate
  norm_num

/-- `Layer: L2` (L2, numerical instance). `p* = 25/41`, so `6097/10000 < p* < 6098/10000`:
`p* ≈ 0.6098`. -/
theorem bimodalDecisionThreshold_approx :
    (6097 / 10000 : ℝ) < bimodalDecisionThreshold ∧
      bimodalDecisionThreshold < 6098 / 10000 := by
  unfold bimodalDecisionThreshold
  norm_num

/-- `Layer: L2` (L2, numerical instance). `s* = 12/41`, so `2926/10000 < s* < 2927/10000`:
`s* ≈ 0.2927`. -/
theorem bimodalPremiumZeroGate_approx :
    (2926 / 10000 : ℝ) < bimodalPremiumZeroGate ∧
      bimodalPremiumZeroGate < 2927 / 10000 := by
  unfold bimodalPremiumZeroGate
  norm_num

/-- `Layer: L2` (L2, numerical instance). The exact value `p* + s* = 37/41`. -/
theorem bimodal_threshold_add_premium_zero_gate_eq :
    bimodalDecisionThreshold + bimodalPremiumZeroGate = 37 / 41 := by
  unfold bimodalDecisionThreshold bimodalPremiumZeroGate
  norm_num

/-- `Layer: L2` (L2, numerical instance). `p* + s* ≈ 0.9024`, precisely
`9024/10000 < p* + s* < 9025/10000`. -/
theorem bimodal_threshold_add_premium_zero_gate_approx :
    (9024 / 10000 : ℝ) < bimodalDecisionThreshold + bimodalPremiumZeroGate ∧
      bimodalDecisionThreshold + bimodalPremiumZeroGate < 9025 / 10000 := by
  unfold bimodalDecisionThreshold bimodalPremiumZeroGate
  norm_num

/-- `Layer: L2` (L2, numerical instance). In the shipped configuration `p* + s* ≠ 1`
because the peaks differ (`3/2 ≠ 13/10`). -/
theorem bimodal_threshold_add_premium_zero_gate_ne_one :
    bimodalDecisionThreshold + bimodalPremiumZeroGate ≠ 1 := by
  unfold bimodalDecisionThreshold bimodalPremiumZeroGate
  norm_num

/-- `Layer: L2` (L2, numerical instance). The premium zero sits exactly at the named gate
value: the two branches are equal at `s = bimodalPremiumZeroGate`. -/
theorem bimodal_premium_zero_at_named_gate :
    bimodalRewardOf bimodalPremiumZeroGate 1 = bimodalRewardOf bimodalPremiumZeroGate 0 := by
  rw [bimodalPremiumZeroGate_eq]
  exact bimodal_premium_zero_at_boundary

/-! ## The parameterized two-peak family -/

/-- `Layer: L2` (auxiliary). `D_c` of the two-peak family: what the gate value buys on the
correct branch, `peakC − underestimation trough`. With `peakC = correctPeak` this is
`correctPremium = 4/5`. -/
noncomputable def peakPremium (peakC : ℝ) : ℝ := peakC - underestimationTrough

/-- `Layer: L2` (auxiliary). `D_w` of the two-peak family: what the gate value costs on the
wrong branch, `peakW − overconfidence trough`. With `peakW = selfAwarePeak` this is
`wrongPenalty = 5/4`. -/
noncomputable def peakPenalty (peakW : ℝ) : ℝ := peakW - overconfidenceTrough

/-- `Layer: L2` (auxiliary). The bimodal reward with free peak heights and the shipped,
fixed troughs. At `s = 1` the correct branch reaches `peakC`; at `s = 0` the wrong branch
reaches `peakW`; the two troughs stay at `7/10` and `1/20`. -/
noncomputable def bimodalRewardOfPeaks (peakC peakW s c : ℝ) : ℝ :=
  if c = 1 then underestimationTrough + peakPremium peakC * s
  else peakW - peakPenalty peakW * s

/-- `Layer: L2` (auxiliary). Correct branch of the two-peak family. -/
@[simp] theorem bimodalRewardOfPeaks_correct (peakC peakW s : ℝ) :
    bimodalRewardOfPeaks peakC peakW s 1 = underestimationTrough + peakPremium peakC * s := by
  simp [bimodalRewardOfPeaks]

/-- `Layer: L2` (auxiliary). Wrong branch of the two-peak family. -/
@[simp] theorem bimodalRewardOfPeaks_incorrect (peakC peakW s : ℝ) :
    bimodalRewardOfPeaks peakC peakW s 0 = peakW - peakPenalty peakW * s := by
  simp [bimodalRewardOfPeaks]

/-- `Layer: L2` (auxiliary). The correct peak corner of the family is `peakC`. -/
theorem bimodalRewardOfPeaks_one_one (peakC peakW : ℝ) :
    bimodalRewardOfPeaks peakC peakW 1 1 = peakC := by
  rw [bimodalRewardOfPeaks_correct]
  unfold peakPremium
  ring

/-- `Layer: L2` (auxiliary). The self-aware peak corner of the family is `peakW`. -/
theorem bimodalRewardOfPeaks_zero_zero (peakC peakW : ℝ) :
    bimodalRewardOfPeaks peakC peakW 0 0 = peakW := by
  rw [bimodalRewardOfPeaks_incorrect]
  unfold peakPenalty
  ring

/-- `Layer: L2` (auxiliary). The underestimation trough corner stays at `7/10`. -/
theorem bimodalRewardOfPeaks_zero_one (peakC peakW : ℝ) :
    bimodalRewardOfPeaks peakC peakW 0 1 = underestimationTrough := by
  rw [bimodalRewardOfPeaks_correct]
  ring

/-- `Layer: L2` (auxiliary). The overconfidence trough corner stays at `1/20`. -/
theorem bimodalRewardOfPeaks_one_zero (peakC peakW : ℝ) :
    bimodalRewardOfPeaks peakC peakW 1 0 = overconfidenceTrough := by
  rw [bimodalRewardOfPeaks_incorrect]
  unfold peakPenalty
  ring

/-- `Layer: L2` (auxiliary). The parameterized family specializes to the shipped bimodal
reward at `peakC = correctPeak`, `peakW = selfAwarePeak`. -/
theorem bimodalRewardOfPeaks_config (s c : ℝ) :
    bimodalRewardOfPeaks correctPeak selfAwarePeak s c = bimodalRewardOf s c := by
  unfold bimodalRewardOfPeaks peakPremium peakPenalty bimodalRewardOf
  unfold correctPeak selfAwarePeak underestimationTrough overconfidenceTrough
  unfold correctPremium wrongPenalty
  rcases eq_or_ne c 1 with hc | hc
  · rw [ite_eq_left hc, ite_eq_left hc]; ring
  · rw [ite_eq_right hc, ite_eq_right hc]; ring

/-- `Layer: L2` (L2, parameterized threshold). The decision threshold of the two-peak
family, `p* = D_w / (D_c + D_w)`. -/
noncomputable def peakDecisionThreshold (peakC peakW : ℝ) : ℝ :=
  peakPenalty peakW / (peakPremium peakC + peakPenalty peakW)

/-- `Layer: L2` (L2, parameterized threshold). The gate value at which the two branches of
the two-peak family cross, `s* = (peakW − underestimation trough) / (D_c + D_w)`. -/
noncomputable def peakGateThreshold (peakC peakW : ℝ) : ℝ :=
  (peakW - underestimationTrough) / (peakPremium peakC + peakPenalty peakW)

/-- `Layer: L2` (auxiliary). The premium of the two-peak family:
`R(1, s) − R(0, s) = (D_c + D_w) · s − (peakW − underestimation trough)`. -/
theorem bimodalRewardOfPeaks_premium (peakC peakW s : ℝ) :
    bimodalRewardOfPeaks peakC peakW s 1 - bimodalRewardOfPeaks peakC peakW s 0 =
      (peakPremium peakC + peakPenalty peakW) * s - (peakW - underestimationTrough) := by
  simp only [bimodalRewardOfPeaks_correct, bimodalRewardOfPeaks_incorrect]
  unfold peakPremium peakPenalty underestimationTrough overconfidenceTrough
  ring

/-- `Layer: L2` (L2, parameterized threshold). The two branches of the two-peak family are
equal at `s = peakGateThreshold`. -/
theorem bimodalRewardOfPeaks_eq_at_gate_threshold (peakC peakW : ℝ)
    (hD : peakPremium peakC + peakPenalty peakW ≠ 0) :
    bimodalRewardOfPeaks peakC peakW (peakGateThreshold peakC peakW) 1 =
      bimodalRewardOfPeaks peakC peakW (peakGateThreshold peakC peakW) 0 := by
  have hprem := bimodalRewardOfPeaks_premium peakC peakW (peakGateThreshold peakC peakW)
  have hzero : (peakPremium peakC + peakPenalty peakW) * peakGateThreshold peakC peakW -
      (peakW - underestimationTrough) = 0 := by
    unfold peakGateThreshold
    field_simp
    ring
  linarith [hprem, hzero]

/-- `Layer: L2` (L2, the two-way condition). For the two-peak family with fixed troughs,
`p* + s* = 1` holds **if and only if** the two peaks are equal. The sum is not an
identity: it is `1` exactly when `peakC = peakW`. -/
theorem peak_threshold_sum_eq_one_iff (peakC peakW : ℝ)
    (hD : peakPremium peakC + peakPenalty peakW ≠ 0) :
    peakDecisionThreshold peakC peakW + peakGateThreshold peakC peakW = 1 ↔
      peakC = peakW := by
  have hsum : peakDecisionThreshold peakC peakW + peakGateThreshold peakC peakW =
      (peakPenalty peakW + (peakW - underestimationTrough)) /
        (peakPremium peakC + peakPenalty peakW) := by
    unfold peakDecisionThreshold peakGateThreshold
    rw [← add_div]
  rw [hsum, div_eq_one_iff_eq hD]
  constructor <;> intro h <;> (simp only [peakPremium, peakPenalty] at h ⊢; linarith)

/-- `Layer: L2` (auxiliary). The shipped decision threshold is the parameterized one at the
shipped peaks. -/
theorem peakDecisionThreshold_config :
    peakDecisionThreshold correctPeak selfAwarePeak = bimodalDecisionThreshold := by
  unfold peakDecisionThreshold bimodalDecisionThreshold
  simp only [peakPremium, peakPenalty, correctPeak, selfAwarePeak, underestimationTrough]
  unfold overconfidenceTrough
  norm_num

/-- `Layer: L2` (auxiliary). The shipped premium zero is the parameterized gate threshold
at the shipped peaks. -/
theorem peakGateThreshold_config :
    peakGateThreshold correctPeak selfAwarePeak = bimodalPremiumZeroGate := by
  unfold peakGateThreshold bimodalPremiumZeroGate
  simp only [peakPremium, peakPenalty, correctPeak, selfAwarePeak, underestimationTrough]
  unfold overconfidenceTrough
  norm_num

/-- `Layer: L2` (L2, shipped instance of the two-way condition). In the shipped
configuration, `p* + s* = 1` holds **if and only if** the correct peak equals the
self-aware peak. Both sides are false (`37/41 ≠ 1`, `3/2 ≠ 13/10`); the content is the
equivalence, obtained from the parameterized family. -/
theorem bimodal_threshold_sum_eq_one_iff_peaks_eq :
    bimodalDecisionThreshold + bimodalPremiumZeroGate = 1 ↔
      correctPeak = selfAwarePeak := by
  rw [← peakDecisionThreshold_config, ← peakGateThreshold_config]
  have hD : peakPremium correctPeak + peakPenalty selfAwarePeak ≠ 0 := by
    simp only [peakPremium, peakPenalty, correctPeak, selfAwarePeak, underestimationTrough]
    unfold overconfidenceTrough
    norm_num
  exact peak_threshold_sum_eq_one_iff correctPeak selfAwarePeak hD

end Frontier.Mechanism

import Frontier.Layers.Protocol

/-!
# Bimodal reward: algebraic facts and the M4 contrast witness (L3, L4)

`Layer: L2` (protocol/mechanism level; analytic side carried in `ℝ`).

This module introduces the *bimodal reward* of spec #89 next to the protocol reward
`Frontier.rewardOf` of `Frontier/Layers/Protocol.lean`. The bimodal shape joins four
corners with a logistic confidence gate `s(q)`:

* correct peak `3/2`, self-aware peak `13/10`, underestimation trough `7/10`,
  overconfidence trough `1/20` (strictly descending);
* `s(q) = (σ((q − θ)/τ) − σ(−θ/τ)) / (σ((1 − θ)/τ) − σ(−θ/τ))` with `σ` the logistic;
* `R(1, s) = 7/10 + (4/5)·s` and `R(0, s) = 13/10 − (5/4)·s`.

Rows delivered here:

* **L3** — the four corner values are exact and strictly descending; the gate takes the
  endpoints exactly (`s(0) = 0`, `s(1) = 1`) and is strictly increasing on `[0, 1]`; each
  reward branch is strictly monotone in its quadrant.
* **L4** — the correct-premium closed form `Δ(s) = (D_c + D_w)·s − (self-aware −
  underestimation)`, vanishing at `s* = 12/41` and strictly negative below it; the harm
  zone boundary exists and is unique both as a gate value and as a confidence `q`.
* **M4 contrast witness** — the paper shape scores "correct at low confidence" and
  "wrong at low confidence" equally (`1` and `1`), while the bimodal shape separates the
  same low-confidence point (`13/10` versus `7/10`). The bimodal lower bound `1/20` is a
  standalone theorem, not part of the M1–M3 series.

## Formalization boundary

* The gate and the reward are carried in `ℝ` (the Python side uses `float`; Lean only
  proves the algebraic facts). The protocol reward `rewardOf` stays in `ℚ`.
* The outcome argument `c` of `bimodalRewardOf` is meaningful only for `c ∈ {0, 1}`.
  The definition sends `c = 1` to the correct branch and every other `c` to the wrong
  branch, so theorems that quantify over `c` assume `c = 0 ∨ c = 1`.
* The harm-zone boundary as a confidence is `q ≈ 0.35303455…` for the default gate
  (`θ = 1/2`, `τ = 1/5`). It solves the transcendental equation `s(q) = 12/41`; no
  elementary closed form is asserted. This module proves the boundary exists and is
  unique (via strict monotonicity and the intermediate value theorem); the numerical
  value is a documented fact of the Python implementation, not a Lean theorem.
-/

namespace Frontier.Mechanism

/-! ## The logistic confidence gate -/

/-- `Layer: L2` (analytic side, `ℝ`). Logistic sigmoid `σ(x) = 1 / (1 + exp(-x))`. -/
noncomputable def sigma (x : ℝ) : ℝ := 1 / (1 + Real.exp (-x))

/-- `Layer: L2`. `sigma` coincides with Mathlib's `Real.sigmoid`. -/
theorem sigma_eq_sigmoid : sigma = Real.sigmoid := by
  funext x
  simp [sigma, Real.sigmoid_def, one_div]

/-- `Layer: L2`. The logistic is positive everywhere. -/
theorem sigma_pos (x : ℝ) : 0 < sigma x := by
  rw [sigma_eq_sigmoid]
  exact Real.sigmoid_pos x

/-- `Layer: L2`. The logistic is less than one everywhere. -/
theorem sigma_lt_one (x : ℝ) : sigma x < 1 := by
  rw [sigma_eq_sigmoid]
  exact Real.sigmoid_lt_one x

/-- `Layer: L2`. The logistic is strictly increasing. -/
theorem sigma_strictMono : StrictMono sigma := by
  rw [sigma_eq_sigmoid]
  exact Real.sigmoid_strictMono

/-- `Layer: L2`. The logistic is injective. -/
theorem sigma_injective : Function.Injective sigma := sigma_strictMono.injective

/-- `Layer: L2`. The logistic is continuous. -/
theorem continuous_sigma : Continuous sigma := by
  rw [sigma_eq_sigmoid]
  exact continuous_sigmoid

/-- `Layer: L2`. The two-sided logistic gate joining the corners.

`s(q) = (σ((q − θ)/τ) − σ(−θ/τ)) / (σ((1 − θ)/τ) − σ(−θ/τ))`, normalized so that
`s(0) = 0` and `s(1) = 1` exactly. `θ` is the semantic midpoint (`1/2` in the shipped
configuration) and `τ > 0` the transition width. -/
noncomputable def gate (θ τ q : ℝ) : ℝ :=
  (sigma ((q - θ) / τ) - sigma ((-θ) / τ)) /
    (sigma ((1 - θ) / τ) - sigma ((-θ) / τ))

/-- `Layer: L2`. The gate's denominator is positive when `τ > 0`. -/
theorem gate_denom_pos (θ τ : ℝ) (hτ : 0 < τ) :
    0 < sigma ((1 - θ) / τ) - sigma ((-θ) / τ) := by
  have hlt : (-θ) / τ < (1 - θ) / τ := div_lt_div_of_pos_right (by linarith) hτ
  have hσ := sigma_strictMono hlt
  linarith

/-- `Layer: L2` (L3). The gate takes the left endpoint exactly: `s(0) = 0`. -/
theorem gate_zero (θ τ : ℝ) : gate θ τ 0 = 0 := by
  simp only [gate]
  have h : (0 - θ) / τ = (-θ) / τ := by ring
  rw [h]
  simp

/-- `Layer: L2` (L3). The gate takes the right endpoint exactly: `s(1) = 1` for `τ ≠ 0`. -/
theorem gate_one (θ τ : ℝ) (hτ : τ ≠ 0) : gate θ τ 1 = 1 := by
  simp only [gate]
  exact div_self (by
    intro h
    have hsig : sigma ((1 - θ) / τ) = sigma ((-θ) / τ) := sub_eq_zero.mp h
    have heq : (1 - θ) / τ = (-θ) / τ := sigma_injective hsig
    have h2 : (1 - θ) = -θ := by
      have := congrArg (fun x => x * τ) heq
      rwa [div_mul_cancel₀ _ hτ, div_mul_cancel₀ _ hτ] at this
    linarith)

/-- `Layer: L2` (L3). On the unit interval the gate is strictly increasing. -/
theorem gate_strictMonoOn (θ τ : ℝ) (_hθ0 : 0 < θ) (_hθ1 : θ < 1) (hτ : 0 < τ) :
    StrictMonoOn (fun q => gate θ τ q) (Set.Icc 0 1) := by
  intro q1 _ q2 _ hlt
  simp only [gate]
  have hD := gate_denom_pos θ τ hτ
  have hnum : sigma ((q1 - θ) / τ) - sigma ((-θ) / τ) <
      sigma ((q2 - θ) / τ) - sigma ((-θ) / τ) := by
    have hinner : (q1 - θ) / τ < (q2 - θ) / τ :=
      div_lt_div_of_pos_right (by linarith) hτ
    have hσ := sigma_strictMono hinner
    linarith
  exact div_lt_div_of_pos_right hnum hD

/-- `Layer: L2`. The gate is continuous in `q`. -/
theorem continuous_gate (θ τ : ℝ) : Continuous (fun q => gate θ τ q) := by
  simp only [gate]
  have h : Continuous fun q : ℝ => sigma ((q - θ) / τ) := by
    have hinner : Continuous fun q : ℝ => (q - θ) / τ :=
      (continuous_id.sub continuous_const).div_const τ
    exact continuous_sigma.comp hinner
  exact (h.sub continuous_const).div_const _

/-- `Layer: L2` (L3). For `0 < θ < 1`, `τ > 0`, the gate maps `[0, 1]` into itself. -/
theorem gate_mem_unit (θ τ : ℝ) (hθ0 : 0 < θ) (hθ1 : θ < 1) (hτ : 0 < τ)
    (q : ℝ) (hq : q ∈ Set.Icc 0 1) : gate θ τ q ∈ Set.Icc 0 1 := by
  have hmono := (gate_strictMonoOn θ τ hθ0 hθ1 hτ).monotoneOn
  have h0 : gate θ τ 0 = 0 := gate_zero θ τ
  have h1 : gate θ τ 1 = 1 := gate_one θ τ (ne_of_gt hτ)
  constructor
  · have := hmono (Set.left_mem_Icc.mpr (by norm_num : (0 : ℝ) ≤ 1)) hq hq.1
    simpa [h0] using this
  · have := hmono hq (Set.right_mem_Icc.mpr (by norm_num : (0 : ℝ) ≤ 1)) hq.2
    simpa [h1] using this

/-! ## The bimodal reward and its corners -/

/-- `Layer: L2`. Correct peak (correct and fully confident). -/
noncomputable def correctPeak : ℝ := 3 / 2

/-- `Layer: L2`. Self-aware peak (wrong but fully unsure). -/
noncomputable def selfAwarePeak : ℝ := 13 / 10

/-- `Layer: L2`. Underestimation trough (correct but fully unsure). -/
noncomputable def underestimationTrough : ℝ := 7 / 10

/-- `Layer: L2`. Overconfidence trough (wrong and fully confident). -/
noncomputable def overconfidenceTrough : ℝ := 1 / 20

/-- `Layer: L2`. `D_c`: what confidence buys on the correct branch. -/
noncomputable def correctPremium : ℝ := 4 / 5

/-- `Layer: L2`. `D_w`: what confidence costs on the wrong branch. -/
noncomputable def wrongPenalty : ℝ := 5 / 4

/-- `Layer: L2`. The bimodal reward as a function of the gate value `s`.

`bimodalRewardOf s c` is the correct branch `7/10 + (4/5)·s` when `c = 1`, and the wrong
branch `13/10 − (5/4)·s` for every other `c` (informally, `c = 0`). The gate value `s` is
the first argument so that the algebra is about `s` directly; `c` is meaningful only for
`0` and `1`. -/
noncomputable def bimodalRewardOf (s c : ℝ) : ℝ :=
  if c = 1 then underestimationTrough + correctPremium * s
  else selfAwarePeak - wrongPenalty * s

/-- `Layer: L2`. Correct branch at gate value `s`: `7/10 + (4/5)·s`. -/
@[simp] theorem bimodalRewardOf_correct (s : ℝ) :
    bimodalRewardOf s 1 = 7 / 10 + 4 / 5 * s := by
  simp [bimodalRewardOf, underestimationTrough, correctPremium]

/-- `Layer: L2`. Wrong branch at gate value `s`: `13/10 − (5/4)·s`. -/
@[simp] theorem bimodalRewardOf_incorrect (s : ℝ) :
    bimodalRewardOf s 0 = 13 / 10 - 5 / 4 * s := by
  simp [bimodalRewardOf, selfAwarePeak, wrongPenalty]

/-- `Layer: L2` (L3). Correct peak corner (`s = 1`, `c = 1`): `3/2`. -/
theorem bimodalRewardOf_one_one : bimodalRewardOf 1 1 = 3 / 2 := by
  rw [bimodalRewardOf_correct]; norm_num

/-- `Layer: L2` (L3). Self-aware peak corner (`s = 0`, `c = 0`): `13/10`. -/
theorem bimodalRewardOf_zero_zero : bimodalRewardOf 0 0 = 13 / 10 := by
  rw [bimodalRewardOf_incorrect]; norm_num

/-- `Layer: L2` (L3). Underestimation trough corner (`s = 0`, `c = 1`): `7/10`. -/
theorem bimodalRewardOf_zero_one : bimodalRewardOf 0 1 = 7 / 10 := by
  rw [bimodalRewardOf_correct]; norm_num

/-- `Layer: L2` (L3). Overconfidence trough corner (`s = 1`, `c = 0`): `1/20`. -/
theorem bimodalRewardOf_one_zero : bimodalRewardOf 1 0 = 1 / 20 := by
  rw [bimodalRewardOf_incorrect]; norm_num

/-- `Layer: L2` (L3). The four corners are strictly descending:
correct peak > self-aware peak > underestimation trough > overconfidence trough. -/
theorem bimodal_corners_strictly_descending :
    bimodalRewardOf 1 1 > bimodalRewardOf 0 0 ∧
      bimodalRewardOf 0 0 > bimodalRewardOf 0 1 ∧
      bimodalRewardOf 0 1 > bimodalRewardOf 1 0 := by
  rw [bimodalRewardOf_one_one, bimodalRewardOf_zero_zero,
    bimodalRewardOf_zero_one, bimodalRewardOf_one_zero]
  norm_num

/-- `Layer: L2` (L3). On `s ≥ 0` the correct branch is strictly increasing. -/
theorem bimodal_correct_strictMono :
    StrictMonoOn (fun s => bimodalRewardOf s 1) (Set.Ici 0) := by
  intro s1 _ s2 _ hlt
  simp only [bimodalRewardOf_correct]
  nlinarith

/-- `Layer: L2` (L3). On `s ≥ 0` the wrong branch is strictly decreasing. -/
theorem bimodal_incorrect_strictAnti :
    StrictAntiOn (fun s => bimodalRewardOf s 0) (Set.Ici 0) := by
  intro s1 _ s2 _ hlt
  simp only [bimodalRewardOf_incorrect]
  nlinarith

/-! ## The correct premium (L4) -/

/-- `Layer: L2` (L4). The correct premium in closed form with the named constants:
`Δ(s) = (D_c + D_w)·s − (self-aware peak − underestimation trough)`. -/
theorem bimodal_correct_premium_closed_form (s : ℝ) :
    bimodalRewardOf s 1 - bimodalRewardOf s 0 =
      (correctPremium + wrongPenalty) * s - (selfAwarePeak - underestimationTrough) := by
  rw [bimodalRewardOf_correct, bimodalRewardOf_incorrect]
  unfold correctPremium wrongPenalty selfAwarePeak underestimationTrough
  ring

/-- `Layer: L2` (L4). The correct premium as a numeric linear form. -/
theorem bimodal_correct_premium (s : ℝ) :
    bimodalRewardOf s 1 - bimodalRewardOf s 0 =
      (4 / 5 + 5 / 4) * s - (13 / 10 - 7 / 10) := by
  rw [bimodalRewardOf_correct, bimodalRewardOf_incorrect]
  ring

/-- `Layer: L2` (L4). The premium's zero is `s* = 12/41 = (3/5)/(41/20)`. -/
theorem bimodal_premium_boundary_closed_form :
    (4 / 5 + 5 / 4) * (12 / 41) - (13 / 10 - 7 / 10) = 0 := by
  norm_num

/-- `Layer: L2` (L4). At `s* = 12/41` the two branches are equal. -/
theorem bimodal_premium_zero_at_boundary :
    bimodalRewardOf (12 / 41) 1 = bimodalRewardOf (12 / 41) 0 := by
  rw [bimodalRewardOf_correct, bimodalRewardOf_incorrect]
  norm_num

/-- `Layer: L2` (L4). Below `s* = 12/41` the correct premium is strictly negative:
the wrong branch outscores the correct branch (the harm zone). -/
theorem bimodal_premium_neg_below_boundary (s : ℝ) (h : s < 12 / 41) :
    bimodalRewardOf s 1 - bimodalRewardOf s 0 < 0 := by
  rw [bimodal_correct_premium]
  nlinarith

/-- `Layer: L2` (L4). The premium vanishes exactly at `s* = 12/41`. -/
theorem bimodal_premium_eq_zero_iff (s : ℝ) :
    bimodalRewardOf s 1 - bimodalRewardOf s 0 = 0 ↔ s = 12 / 41 := by
  rw [bimodal_correct_premium]
  constructor
  · intro h; nlinarith
  · intro h; rw [h]; norm_num

/-- `Layer: L2` (L4). The two branches are equal at a unique gate value in `[0, 1]`,
namely `s* = 12/41` (the harm-zone boundary as a gate value). -/
theorem bimodal_harm_zone_boundary_unique :
    ∃! s : ℝ, s ∈ Set.Icc 0 1 ∧ bimodalRewardOf s 1 = bimodalRewardOf s 0 := by
  refine ⟨12 / 41, ⟨by norm_num, ?_⟩, ?_⟩
  · rw [bimodalRewardOf_correct, bimodalRewardOf_incorrect]; norm_num
  · intro s hs
    have h : bimodalRewardOf s 1 - bimodalRewardOf s 0 = 0 := sub_eq_zero.mpr hs.2
    exact (bimodal_premium_eq_zero_iff s).mp h

/-- `Layer: L2` (L4). For `0 < θ < 1`, `τ > 0`, there is a unique `q ∈ [0, 1]` whose
gate value is the harm-zone boundary `s* = 12/41`. This is the confidence at which the
wrong branch overtakes the correct branch. -/
theorem existsUnique_gate_eq_harm_boundary (θ τ : ℝ) (hθ0 : 0 < θ) (hθ1 : θ < 1)
    (hτ : 0 < τ) :
    ∃! q : ℝ, q ∈ Set.Icc 0 1 ∧ gate θ τ q = 12 / 41 := by
  have hmono := gate_strictMonoOn θ τ hθ0 hθ1 hτ
  have hcont : ContinuousOn (fun q => gate θ τ q) (Set.Icc (0 : ℝ) 1) :=
    (continuous_gate θ τ).continuousOn
  have hmem : (12 / 41 : ℝ) ∈ Set.Icc (gate θ τ 0) (gate θ τ 1) := by
    rw [gate_zero, gate_one θ τ (ne_of_gt hτ)]
    exact ⟨by norm_num, by norm_num⟩
  obtain ⟨q, hq, hqeq⟩ := (intermediate_value_Icc (show (0 : ℝ) ≤ 1 by norm_num) hcont) hmem
  refine ⟨q, ⟨hq, hqeq⟩, ?_⟩
  intro y hy
  exact hmono.injOn hy.1 hq (hy.2.trans hqeq.symm)

/-- `Layer: L2` (L4). The harm-zone boundary as a confidence: there is a unique
`q ∈ [0, 1]` with `R(wrong, s(q)) = R(correct, s(q))`. -/
theorem existsUnique_harm_zone_confidence (θ τ : ℝ) (hθ0 : 0 < θ) (hθ1 : θ < 1)
    (hτ : 0 < τ) :
    ∃! q : ℝ, q ∈ Set.Icc 0 1 ∧
      bimodalRewardOf (gate θ τ q) 0 = bimodalRewardOf (gate θ τ q) 1 := by
  obtain ⟨q, hq, huniq⟩ := existsUnique_gate_eq_harm_boundary θ τ hθ0 hθ1 hτ
  refine ⟨q, ⟨hq.1, ?_⟩, ?_⟩
  · rw [hq.2]; exact (bimodal_premium_zero_at_boundary).symm
  · intro y hy
    apply huniq
    refine ⟨hy.1, ?_⟩
    have h : bimodalRewardOf (gate θ τ y) 1 - bimodalRewardOf (gate θ τ y) 0 = 0 := by
      rw [sub_eq_zero]; exact hy.2.symm
    exact (bimodal_premium_eq_zero_iff (gate θ τ y)).mp h

/-! ## The gate-composed reward and the lower bound -/

/-- `Layer: L2`. The bimodal reward composed with the gate: `R(c, q) = R(c, s(q))`. -/
noncomputable def bimodalReward (θ τ : ℝ) (c q : ℝ) : ℝ :=
  bimodalRewardOf (gate θ τ q) c

/-- `Layer: L2` (standalone; not part of M1–M3). On `s ∈ [0, 1]` the bimodal reward is
at least the overconfidence trough `1/20`, the global minimum of the shape. -/
theorem bimodal_reward_ge_overconfidence_trough (s c : ℝ)
    (_hs0 : 0 ≤ s) (hs1 : s ≤ 1) (hc : c = 0 ∨ c = 1) :
    1 / 20 ≤ bimodalRewardOf s c := by
  rcases hc with rfl | rfl
  · rw [bimodalRewardOf_incorrect]; nlinarith
  · rw [bimodalRewardOf_correct]; nlinarith

/-! ## M4 contrast witness -/

/-- `Layer: L2` (M4 witness; paper shape). At zero confidence the paper shape scores a
correct answer and a wrong answer equally: `R(做对, q=0) = R(做错, q=0) = 1`. -/
theorem mech_low_confidence_paper_equal :
    rewardOf true 0 0 = rewardOf true 1 0 := by
  unfold rewardOf
  norm_num

/-- `Layer: L2` (M4 witness; bimodal shape). At the same low-confidence gate value
`s = 0` the bimodal shape separates the two outcomes: `R(做错, s=0) = 13/10` and
`R(做对, s=0) = 7/10`, with explicit values. -/
theorem mech_low_confidence_bimodal_differs :
    bimodalRewardOf 0 0 ≠ bimodalRewardOf 0 1 ∧
      bimodalRewardOf 0 0 = 13 / 10 ∧ bimodalRewardOf 0 1 = 7 / 10 := by
  refine ⟨?_, bimodalRewardOf_zero_zero, bimodalRewardOf_zero_one⟩
  rw [bimodalRewardOf_zero_zero, bimodalRewardOf_zero_one]
  norm_num

end Frontier.Mechanism

import Frontier.Layers.Prob
import Frontier.Bridge.RewardIdentity
import Frontier.Mechanism.Bimodal

/-!
# L5: the reward–metric identity fails for the bimodal shape

`Layer: L2` for the explicit witness values, `Layer: agnostic` for the expectation-level
comparison of the two shapes.

`Frontier.est_reward_expectation_bridge` proves, for the *paper* shape,

  `E[reward] = 1 + (E[C] − Brier)/2`,  `Brier = E[(Q − C)^2]`.

That identity is not a property of "any reward": it is a consequence of the paper shape's
per-point form `1/2 + c/2 + (1 − (c − q)^2)/2`, which on `c ∈ {0, 1}` equals
`1 + c·q − q^2/2`. The re-arrangement uses `c·q − q^2/2 = (c − (c − q)^2)/2` together with
`c^2 = c`, i.e. it is the `0.5·o` (the `c/2`) term and the Brier term that are tied to the
same `q`. The bimodal shape of spec #89 replaces that per-point form by the two branches
`7/10 + (4/5)·s(q)` (correct) and `13/10 − (5/4)·s(q)` (wrong), whose `c`-dependence is a
jump of `3/5 − (41/20)·s(q)` rather than `q`. There is no `0.5·o` term left to re-arrange,
so the identity must fail on some configuration. This module exhibits two.

## Witness A (perfect hard decision)

`Ω = Fin 2` with weights `(1/2, 1/2)`; the two points are `(C, Q) = (1, 1)` and `(0, 0)`
(the confidence is a perfect hard decision: `Q = C` pointwise). With the shipped gate
(`θ = 1/2`, `τ = 1/5`) the gate takes its endpoints exactly, so the bimodal rewards are
the corners `3/2` and `13/10`:

* `E_bimodal = (3/2 + 13/10)/2 = 7/5`;
* `E[C] = 1/2`, `Brier = 0` (hard decision), so the identity's right-hand side is
  `1 + (1/2 − 0)/2 = 5/4`.

`7/5 = 28/20 ≠ 25/20 = 5/4`. This is the config that makes the failure tell the
"why": under a hard decision the Brier score equals the misclassification rate (spec #89,
mathematical fact 3), here `0`. For the paper shape the identity reads
`E[reward] = 1 + accuracy/2 = 1.25` — the paper shape pays exactly `1` for the wrong but
unsure point (`q = 0`). The bimodal shape pays its self-aware peak `13/10` there, so the
average is `0.15` higher. The identity has no term that can absorb that `+3/10` shift:
the shift belongs to the `0.5·o` slot of the paper formula, which the bimodal shape does
not have.

## Witness B (always maximally confident)

Same space and weights, with `(C, Q) = (1, 1)` and `(0, 1)` (the model reports `q = 1`
unconditionally). Now `E[C] = 1/2` and `Brier = 1/2`, so the identity reads
`1 + (1/2 − 1/2)/2 = 1`, while the bimodal reward averages the correct peak and the
overconfidence trough: `(3/2 + 1/20)/2 = 31/40`. The bimodal shape punishes
overconfidence *below* the identity's value, the opposite direction of witness A. Both
witnesses are reported because they show the failure is not a one-sided shift.

## The contrast is in the shape, not in the configuration

`paperExpectation_eq_bridge` casts `est_reward_expectation_bridge` to `ℝ` and shows that
for **every** finite probability space and **every** pair `(C, Q)` the paper shape's
expected reward equals `1 + (E[C] − Brier)/2`. The same configuration therefore satisfies
the identity under the paper shape (`paper_identity_holds_on_witness`) and violates it
under the bimodal shape. The failure is a property of the shape.

## Formalization boundary

* `FinProb` carries rational weights; the protocol reward lives in `ℚ`, the bimodal
  reward and the gate in `ℝ`. This module defines the expected bimodal reward and the
  Brier score as `ℝ`-valued sums over the cast weights (`bimodalExpectation`,
  `brierScore`), and the identity's value as `bridgeIdentityValue`, the `ℝ`-cast of the
  rational right-hand side of `est_reward_expectation_bridge`.
* The witness is a concrete computation on `Fin 2`; the existential is the only
  general statement about failure. No claim is made about which configurations *do*
  satisfy the bimodal identity.
* The existing `RewardIdentity` theorems are imported and used unchanged.
-/

open scoped BigOperators

namespace Frontier.Mechanism

variable {Ω : Type} [Fintype Ω]

/-! ## Comparing the two shapes on a common probability space -/

/-- `Layer: agnostic`. Expected paper-shape reward of a format-valid attempt, as a
real-valued sum over the (cast) rational weights. The paper shape's reward is the
protocol's `rewardOf true`. -/
noncomputable def paperExpectation (P : FinProb Ω) (C Q : Ω → ℚ) : ℝ :=
  ∑ ω, (P.w ω : ℝ) * (Frontier.rewardOf true (C ω) (Q ω) : ℝ)

/-- `Layer: agnostic`. Brier score `E[(Q − C)^2]`, as a real-valued sum over the (cast)
rational weights. -/
noncomputable def brierScore (P : FinProb Ω) (C Q : Ω → ℚ) : ℝ :=
  ∑ ω, (P.w ω : ℝ) * ((Q ω : ℝ) - (C ω : ℝ)) ^ 2

/-- `Layer: agnostic`. The value the paper-shape identity `E[reward] = 1 + (E[C] − Brier)/2`
assigns to a configuration, as a real number: `1 + (E[C] − Brier)/2`. -/
noncomputable def bridgeIdentityValue (P : FinProb Ω) (C Q : Ω → ℚ) : ℝ :=
  1 + ((P.E C : ℝ) - brierScore P C Q) / 2

/-- `Layer: agnostic`. Expected bimodal reward of a format-valid attempt with gate
parameters `θ`, `τ`, as a real-valued sum over the (cast) rational weights. -/
noncomputable def bimodalExpectation (θ τ : ℝ) (P : FinProb Ω) (C Q : Ω → ℚ) : ℝ :=
  ∑ ω, (P.w ω : ℝ) * bimodalReward θ τ (C ω : ℝ) (Q ω : ℝ)

/-- `Layer: agnostic`. A rational expectation casts to the real-valued sum over the cast
weights. -/
theorem E_cast_real (P : FinProb Ω) (X : Ω → ℚ) :
    ((P.E X : ℚ) : ℝ) = ∑ ω, (P.w ω : ℝ) * (X ω : ℝ) := by
  simp only [FinProb.E]
  push_cast
  rfl

/-- `Layer: agnostic`. The real Brier score is the cast of the rational Brier expectation
`E[(Q − C)^2]`. -/
theorem brierScore_eq_cast (P : FinProb Ω) (C Q : Ω → ℚ) :
    brierScore P C Q = ((P.E (fun ω => (Q ω - C ω) ^ 2) : ℚ) : ℝ) := by
  rw [E_cast_real P (fun ω => (Q ω - C ω) ^ 2)]
  simp only [brierScore]
  push_cast
  apply Finset.sum_congr rfl
  intro x _
  ring

/-- `Layer: agnostic` (contrast). For every finite probability space and every pair
`(C, Q)`, the paper shape's expected reward equals the identity's value
`1 + (E[C] − Brier)/2`. This is `est_reward_expectation_bridge` cast from `ℚ` to `ℝ`.

Consequently the failure exhibited for the bimodal shape below is a property of the
shape, not of the configuration: the same configuration satisfies the identity under the
paper shape. -/
theorem paperExpectation_eq_bridge (P : FinProb Ω) (C Q : Ω → ℚ) :
    paperExpectation P C Q = bridgeIdentityValue P C Q := by
  have hbridge := est_reward_expectation_bridge P C Q
  have hleft : paperExpectation P C Q
      = ((P.E (fun ω => 1 / 2 + C ω / 2 + (1 - (Q ω - C ω) ^ 2) / 2) : ℚ) : ℝ) := by
    simp only [paperExpectation, FinProb.E, rewardOf_true]
    push_cast
    apply Finset.sum_congr rfl
    intro x _
    ring
  have hright : bridgeIdentityValue P C Q
      = ((1 + (P.E C - P.E (fun ω => (Q ω - C ω) ^ 2)) / 2 : ℚ) : ℝ) := by
    simp only [bridgeIdentityValue]
    rw [brierScore_eq_cast]
    push_cast
    rfl
  rw [hleft, hright, hbridge]

/-! ## The witness probability space -/

/-- `Layer: L2`. The uniform distribution on two outcomes, weights `(1/2, 1/2)`. -/
def witnessProb : FinProb (Fin 2) where
  w := fun _ => 1 / 2
  nonneg := by intro _; norm_num
  total := by norm_num [Fin.sum_univ_two]

/-- `Layer: L2`. Witness A correctness: the first point is correct, the second wrong. -/
def witnessC : Fin 2 → ℚ := ![1, 0]

/-- `Layer: L2`. Witness A confidence: a perfect hard decision, `Q = C` pointwise. -/
def witnessQ : Fin 2 → ℚ := ![1, 0]

/-- `Layer: L2`. Witness B confidence: always maximally confident. -/
def overconfidentQ : Fin 2 → ℚ := ![1, 1]

/-! ## Witness A: the corners and the two numbers -/

/-- `Layer: L2`. At the correct, fully confident point `(c = 1, q = 1)` the gate is at its
right endpoint, so the bimodal reward is the correct peak `3/2`. -/
theorem bimodal_witness_correct_corner :
    bimodalReward (1 / 2) (1 / 5) 1 1 = 3 / 2 := by
  rw [bimodalReward,
    show gate (1 / 2 : ℝ) (1 / 5 : ℝ) 1 = 1 from gate_one _ _ (by norm_num),
    bimodalRewardOf_correct]
  norm_num

/-- `Layer: L2`. At the wrong, fully unsure point `(c = 0, q = 0)` the gate is at its left
endpoint, so the bimodal reward is the self-aware peak `13/10` — not the paper shape's
`1`. -/
theorem bimodal_witness_wrong_corner :
    bimodalReward (1 / 2) (1 / 5) 0 0 = 13 / 10 := by
  rw [bimodalReward,
    show gate (1 / 2 : ℝ) (1 / 5 : ℝ) 0 = 0 from gate_zero _ _,
    bimodalRewardOf_incorrect]
  norm_num

/-- `Layer: L2` (L5). Expected bimodal reward of witness A:
`(3/2 + 13/10)/2 = 7/5`. -/
theorem bimodal_witness_expectation :
    bimodalExpectation (1 / 2) (1 / 5) witnessProb witnessC witnessQ = 7 / 5 := by
  simp [bimodalExpectation, witnessProb, witnessC, witnessQ, Fin.sum_univ_two]
  unfold bimodalReward
  rw [show gate (2⁻¹ : ℝ) (5⁻¹ : ℝ) 1 = 1 from gate_one _ _ (by norm_num),
    show gate (2⁻¹ : ℝ) (5⁻¹ : ℝ) 0 = 0 from gate_zero _ _]
  norm_num [bimodalRewardOf_correct, bimodalRewardOf_incorrect]

/-- `Layer: L2` (L5). The identity's value on witness A: `E[C] = 1/2`, `Brier = 0`
(hard decision), hence `1 + (1/2 − 0)/2 = 5/4`. -/
theorem bimodal_witness_bridge_value :
    bridgeIdentityValue witnessProb witnessC witnessQ = 5 / 4 := by
  simp [bridgeIdentityValue, brierScore, FinProb.E, witnessProb, witnessC, witnessQ,
    Fin.sum_univ_two]
  norm_num

/-- `Layer: L2` (L5, main witness). On witness A the bimodal expected reward `7/5` is not
the identity's value `5/4`: `E_bimodal ≠ 1 + (E[C] − Brier)/2`. -/
theorem bimodal_reward_identity_fails :
    bimodalExpectation (1 / 2) (1 / 5) witnessProb witnessC witnessQ
      ≠ bridgeIdentityValue witnessProb witnessC witnessQ := by
  rw [bimodal_witness_expectation, bimodal_witness_bridge_value]
  norm_num

/-- `Layer: L2` (L5, existence). There is a finite probability space and a pair `(C, Q)`
on which the bimodal expected reward differs from `1 + (E[C] − Brier)/2`. -/
theorem exists_bimodal_reward_identity_fails :
    ∃ (P : FinProb (Fin 2)) (C Q : Fin 2 → ℚ),
      bimodalExpectation (1 / 2) (1 / 5) P C Q ≠ bridgeIdentityValue P C Q :=
  ⟨witnessProb, witnessC, witnessQ, bimodal_reward_identity_fails⟩

/-- `Layer: agnostic` (L5, contrast). On the same configuration the paper shape satisfies
the identity: its expected reward equals `1 + (E[C] − Brier)/2`. -/
theorem paper_identity_holds_on_witness :
    paperExpectation witnessProb witnessC witnessQ
      = bridgeIdentityValue witnessProb witnessC witnessQ :=
  paperExpectation_eq_bridge witnessProb witnessC witnessQ

/-! ## Witness B: the overconfident direction -/

/-- `Layer: L2` (L5). Expected bimodal reward of witness B (always `q = 1`):
`(3/2 + 1/20)/2 = 31/40`. -/
theorem bimodal_overconfident_expectation :
    bimodalExpectation (1 / 2) (1 / 5) witnessProb witnessC overconfidentQ = 31 / 40 := by
  simp [bimodalExpectation, witnessProb, witnessC, overconfidentQ, Fin.sum_univ_two]
  unfold bimodalReward
  rw [show gate (2⁻¹ : ℝ) (5⁻¹ : ℝ) 1 = 1 from gate_one _ _ (by norm_num)]
  norm_num [bimodalRewardOf_correct, bimodalRewardOf_incorrect]

/-- `Layer: L2` (L5). The identity's value on witness B: `E[C] = 1/2`,
`Brier = 1/2`, hence `1 + (1/2 − 1/2)/2 = 1`. -/
theorem bimodal_overconfident_bridge_value :
    bridgeIdentityValue witnessProb witnessC overconfidentQ = 1 := by
  simp [bridgeIdentityValue, brierScore, FinProb.E, witnessProb, witnessC, overconfidentQ,
    Fin.sum_univ_two]

/-- `Layer: L2` (L5, second witness). On witness B the bimodal expected reward `31/40`
is not the identity's value `1`, and it errs below rather than above: the failure is not a
one-sided shift. -/
theorem bimodal_reward_identity_fails_overconfident :
    bimodalExpectation (1 / 2) (1 / 5) witnessProb witnessC overconfidentQ
      ≠ bridgeIdentityValue witnessProb witnessC overconfidentQ := by
  rw [bimodal_overconfident_expectation, bimodal_overconfident_bridge_value]
  norm_num

end Frontier.Mechanism

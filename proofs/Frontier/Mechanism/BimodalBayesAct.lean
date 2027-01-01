import Frontier.Mechanism.Bimodal

/-! # Bimodal-shape Bayes act: the optimum is attained at a corner -/

namespace Frontier.Mechanism

/-- Expected bimodal reward at true correctness probability `p` and reported
confidence `q`: the two-point weighted average over `c ∈ {0, 1}` composed with the
gate `s = gate θ τ q`. -/
noncomputable def expectedBimodalReward (θ τ p q : ℝ) : ℝ :=
  p * bimodalRewardOf (gate θ τ q) 1 + (1 - p) * bimodalRewardOf (gate θ τ q) 0

/-- The expected reward written with the gate-composed reward `bimodalReward`. -/
theorem expectedBimodalReward_eq (θ τ p q : ℝ) :
    expectedBimodalReward θ τ p q =
      p * bimodalReward θ τ 1 q + (1 - p) * bimodalReward θ τ 0 q := by
  rfl

/-- For `θ ∈ (0, 1)`, `τ > 0`, `q ∈ [0, 1]`, the expected bimodal reward is at most the
better of its two endpoint values: being affine in the gate value, it is maximized at a
corner. -/
theorem mech_bayes_act_bimodal_endpoint_max (θ τ : ℝ) (hθ0 : 0 < θ) (hθ1 : θ < 1)
    (hτ : 0 < τ) (p q : ℝ) (_hp0 : 0 ≤ p) (_hp1 : p ≤ 1) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    expectedBimodalReward θ τ p q ≤
      max (expectedBimodalReward θ τ p 0) (expectedBimodalReward θ τ p 1) := by
  have hm : gate θ τ q ∈ Set.Icc (0 : ℝ) 1 :=
    gate_mem_unit θ τ hθ0 hθ1 hτ q ⟨hq0, hq1⟩
  have hcomb : expectedBimodalReward θ τ p q =
      (1 - gate θ τ q) * expectedBimodalReward θ τ p 0 +
        gate θ τ q * expectedBimodalReward θ τ p 1 := by
    simp [expectedBimodalReward, gate_zero, gate_one θ τ (ne_of_gt hτ), bimodalRewardOf]
    ring
  set M := max (expectedBimodalReward θ τ p 0) (expectedBimodalReward θ τ p 1)
  have h0 : expectedBimodalReward θ τ p 0 ≤ M := le_max_left _ _
  have h1 : expectedBimodalReward θ τ p 1 ≤ M := le_max_right _ _
  calc expectedBimodalReward θ τ p q
      = (1 - gate θ τ q) * expectedBimodalReward θ τ p 0 +
          gate θ τ q * expectedBimodalReward θ τ p 1 := hcomb
    _ ≤ (1 - gate θ τ q) * M + gate θ τ q * M :=
        add_le_add (mul_le_mul_of_nonneg_left h0 (by linarith [hm.2]))
          (mul_le_mul_of_nonneg_left h1 hm.1)
    _ = M := by ring

end Frontier.Mechanism

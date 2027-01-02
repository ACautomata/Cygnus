import Frontier.Layers.Protocol

/-! # Direct dependence term of the reward on confidence: `∂R/∂q = c - q` in `ℝ`, not training. -/

noncomputable section

namespace Frontier

/-- The format-valid reward lifted to `ℝ` as a function of the confidence `q`. -/
def rewardQ (c q : ℝ) : ℝ := 1 / 2 + c / 2 + (1 - (c - q) ^ 2) / 2

/-- The direct dependence term: the reward's derivative in the confidence is `c - q`. -/
theorem est_reward_deriv_q (c q : ℝ) : deriv (fun x => rewardQ c x) q = c - q := by
  have h : HasDerivAt (fun x : ℝ => rewardQ c x) (c - q) q := by
    unfold rewardQ
    have hsq : HasDerivAt (fun x : ℝ => (c - x) ^ 2) (2 * (c - q) * (-1)) q := by
      have h1 : HasDerivAt (fun x : ℝ => c - x) (-1) q := by
        have h0 := (hasDerivAt_const (c := (c : ℝ)) (x := q)).sub
          (hasDerivAt_id' (x := q))
        convert h0 using 1
        norm_num
      have h2 := h1.pow 2
      convert h2 using 1
      ring
    have hbrier : HasDerivAt (fun x : ℝ => (1 - (c - x) ^ 2) / 2) (c - q) q := by
      have hsub : HasDerivAt (fun x : ℝ => 1 - (c - x) ^ 2)
          (0 - 2 * (c - q) * (-1)) q :=
        (hasDerivAt_const (c := (1 : ℝ)) (x := q)).sub hsq
      have hdiv := hsub.div_const 2
      convert hdiv using 1
      ring
    have hconst : HasDerivAt (fun _ : ℝ => 1 / 2 + c / 2) 0 q :=
      hasDerivAt_const (c := (1 / 2 + c / 2 : ℝ)) (x := q)
    have hadd := hconst.add hbrier
    convert hadd using 1
    ring
  exact h.deriv

end Frontier

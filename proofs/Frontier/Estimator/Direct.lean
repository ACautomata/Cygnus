import Frontier.Layers.Protocol
import Frontier.Layers.Prob

/-!
# E5: direct dependence term and flip-surface structure

`Layer: L2` (analytic side, spliced with the finite probability layer).

This file formalizes the analytic behaviour of the rubric-RLCR reward as a function of the
confidence channel `q`: the partial derivative `∂R/∂q = c - q`, its range on the unit
square, the chain rule through a parameter-dependent greedy score, and the structure of a
greedy score under a parameter sweep (locally constant off a finite flip surface, hence
zero derivative there).

**Two-domain splice.** The probability layer `Frontier.Layers.Prob` is rational (`ℚ`) and
finite; the derivative layer of this file is real (`ℝ`) and analytic. The two domains meet
only at the level of the *statement*: a greedy score is one rational number per solve
segment (zero conditional variance, E3), and here we study how that one number moves when
the trainer parameter `θ : ℝ` moves. No Lean theorem of this file crosses the domains; the
splice is spelled out in the docstrings of the two witnesses.

No statement of this file uses the L1 per-question accuracy `p`.
-/

noncomputable section

open Filter

namespace Frontier

/-- The (format-valid) reward of the protocol, lifted to `ℝ` as a function of the
confidence `q`. This is the same shape as `Frontier.rewardOf true c q` (`Layers/Protocol`);
the real version is the object whose derivative the E5 statements study. -/
def rewardQ (c q : ℝ) : ℝ := 1 / 2 + c / 2 + (1 - (c - q) ^ 2) / 2

/-- `Layer: L2`.

Analytic form of the direct dependence: the reward as a function of the confidence has
derivative `c - q` at `q`. This is the `∂R/∂q` term of E5 (the direct dependence term);
its range on the unit square is `[-1, 1]` (`est_reward_deriv_q_mem_Icc`). -/
theorem est_reward_hasDerivAt (c q : ℝ) :
    HasDerivAt (fun x : ℝ => rewardQ c x) (c - q) q := by
  unfold rewardQ
  have hsq : HasDerivAt (fun x : ℝ => (c - x) ^ 2) (2 * (c - q) * (-1)) q := by
    have h1 : HasDerivAt (fun x : ℝ => c - x) (-1) q := by
      have h := (hasDerivAt_const (c := (c : ℝ)) (x := q)).sub
        (hasDerivAt_id' (x := q))
      convert h using 1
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

/-- `Layer: L2`.

The direct dependence term: `deriv (fun x => rewardQ c x) q = c - q`. -/
theorem est_reward_deriv_q (c q : ℝ) : deriv (fun x => rewardQ c x) q = c - q :=
  (est_reward_hasDerivAt c q).deriv

/-- `Layer: L2`.

On the unit square (`c ∈ {0,1}`, `q ∈ [0,1]`) the direct dependence term takes values in
`[-1, 1]`. This is the bound carried by the grid check `grid_deriv_bound`. -/
theorem est_reward_deriv_q_mem_Icc (c q : ℝ) (hc : c = 0 ∨ c = 1)
    (h0 : 0 ≤ q) (h1 : q ≤ 1) : c - q ∈ Set.Icc (-1 : ℝ) 1 := by
  rcases hc with rfl | rfl <;> constructor <;> linarith

/-- `Layer: L2`.

Chain rule for the direct dependence term: if the greedy confidence is a differentiable
function `q(θ)` of the parameter with derivative `q'`, then the reward along the parameter
path has derivative `(c - q θ) * q'`. The factor `c - q θ` is the direct term; keeping it
separate from `q'` is what distinguishes it from score-function (log-derivative) terms. -/
theorem est_reward_chain_rule (c : ℝ) (q : ℝ → ℝ) (θ q' : ℝ)
    (h : HasDerivAt q q' θ) :
    HasDerivAt (fun θ' => rewardQ c (q θ')) ((c - q θ) * q') θ :=
  HasDerivAt.comp (h := q) (x := θ) (est_reward_hasDerivAt c (q θ)) h

/-- `Layer: agnostic`.

A function that is eventually equal to its value at `θ` is locally constant there, hence
has vanishing derivative. This is the `Filter.EventuallyEq.deriv_eq` recipe of the proof
layer. -/
theorem est_deriv_zero_of_locally_const (q : ℝ → ℝ) (θ : ℝ)
    (h : ∀ᶠ θ' in nhds θ, q θ' = q θ) : deriv q θ = 0 := by
  rw [Filter.EventuallyEq.deriv_eq h, deriv_const]

/-- `Layer: L2`.

The **flip surface** of a parameterized greedy confidence: a finite set `S` of switch
points outside which `q` is locally constant. In the greedy-decoding structure the flip
surface is the finite set of parameters at which the argmax of the score changes; "almost
everywhere" below means "outside this finite set". -/
def EventuallyConstantOutside (q : ℝ → ℝ) (S : Finset ℝ) : Prop :=
  ∀ θ, θ ∉ S → ∀ᶠ θ' in nhds θ, q θ' = q θ

/-- `Layer: L2`.

Vanshing of the direct dependence term off the flip surface: if the greedy confidence is
locally constant outside the finite set `S` (`EventuallyConstantOutside`), then for every
`θ ∉ S` its derivative — hence the direct term `(c - q θ) * q'` of
`est_reward_chain_rule` — vanishes at `θ`. The direct term is therefore supported on the
flip surface (the finite set `S`). -/
theorem est_direct_terms_vanishing_off_flips (q : ℝ → ℝ) (S : Finset ℝ)
    (h : EventuallyConstantOutside q S) (θ : ℝ) (hθ : θ ∉ S) : deriv q θ = 0 :=
  est_deriv_zero_of_locally_const q θ (h θ hθ)

/-- `Layer: L2` (witness; two-domain splice).

`Var(q | y) = 0` does **not** imply that the confidence is independent of the parameter.

Probability side (`ℚ`): a deterministic scoring channel — one score value per solve
segment, with no additional randomness — has zero finite variance, for every distribution
over the sample space. Analytic side (`ℝ`): the greedy score `q(θ) = θ²` is a perfectly
deterministic function of `θ`, yet its derivative at `θ = 1` is `2 ≠ 0`.

The two domains are spliced only in this docstring: the Lean statement collects the
probability-side zero-variance fact and the analytic-side nonzero-derivative fact, and the
splice point is exactly the interpretation "the score is a deterministic function of the
parameter" that no single Lean type carries across `ℚ` and `ℝ`. -/
theorem est_var_zero_not_imply_param_indep_witness :
    (∀ (P : FinProb (Fin 2)) (a : ℚ), P.Var (fun _ : Fin 2 => a) = 0) ∧
    (∃ q : ℝ → ℝ, (∀ θ, q θ = θ ^ 2) ∧ deriv q 1 = 2 ∧ (2 : ℝ) ≠ 0) := by
  constructor
  · intro P a
    rw [FinProb.var_eq, FinProb.E_const, FinProb.E_const]
    ring
  · refine ⟨fun θ => θ ^ 2, fun _ => rfl, ?_, by norm_num⟩
    norm_num [deriv_pow]

/-- `Layer: L2` (witness).

At the typical protocol point `c = 1`, `q = 1/2` the direct dependence term is nonzero:
`c - q = 1/2 ≠ 0`. Hence the direct term cannot be dropped from `dR/dθ` in general, and
any formal argument that only accounts for score-function terms misses it at this point. -/
theorem est_direct_term_nonzero_witness :
    (1 : ℝ) - 1 / 2 = 1 / 2 ∧ (1 / 2 : ℝ) ≠ 0 := by
  norm_num

/-- `Layer: L2`.

A one-dimensional flip surface in the small: the step score
`fun x => if x ≤ t then v1 else v0` is locally constant on each side of its single switch
point `t`, so its derivative vanishes at every `θ ≠ t`. The direct term of the reward is
therefore supported on the flip point `t`. -/
theorem est_direct_supported_on_flips (t v0 v1 θ : ℝ) (hθ : θ ≠ t) :
    deriv (fun x : ℝ => if x ≤ t then v1 else v0) θ = 0 := by
  rcases lt_or_gt_of_ne hθ with hlt | hgt
  · apply est_deriv_zero_of_locally_const
    filter_upwards [isOpen_Iio.mem_nhds hlt] with x hx
    have hx' : x < t := hx
    simp [le_of_lt hx', le_of_lt hlt]
  · apply est_deriv_zero_of_locally_const
    filter_upwards [isOpen_Ioi.mem_nhds hgt] with x hx
    have hx' : t < x := hx
    simp [not_le.mpr hx', not_le.mpr hgt]

end Frontier

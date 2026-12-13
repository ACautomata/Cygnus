import Frontier.Grid.Params

/-!
# E5 direct-dependence grid checks

`Layer: agnostic` (grid/decision layer).

Integer-scaled decision facts behind the E5 direct-dependence statements of
`Frontier/Estimator/Direct.lean`:

* `grid_deriv_bound` is the scaled range bound `c - q ∈ [-1, 1]` of the direct term
  (`est_reward_deriv_q_mem_Icc`) on the grid `c ∈ {0,1}`, `q = n/20`; at scale `20` the
  direct term is `20 * cNum c - qNum n ∈ [-20, 20]`.
* `grid_direct_term_difference_quotient` is a finite-difference quotient at step
  `h = 1/20` for a greedy confidence with a single flip: on the parameter grid
  `θ_n = n/20`, `flipScore` takes the numerator value `0` up to `n = 10` and `20`
  (= confidence `1`) after it. Writing the score in `q` units, the difference
  `Δq / h = ΔflipScore` is `20` at the flip `n = 10` and `0` at every other grid point:
  the direct term of a step score is supported on the flip surface.

All grid statements are decided in the kernel (`decide`) on `Fin`/`Bool`/`ℤ`; the `_rat`
corollaries translate the integer statements back to `ℚ`, in the style of
`Grid/BridgeGrid.lean`.
-/

namespace Frontier.Grid

/-- `Layer: agnostic`.

Scaled range bound of the direct term: for every correctness `c ∈ {0,1}` and every grid
confidence `q = n/20`, `20 * c - n` lies in `[-20, 20]`, i.e. `c - q ∈ [-1, 1]`. -/
theorem grid_deriv_bound :
    ∀ (c : Bool) (n : Fin 21),
      -(20 : ℤ) ≤ 20 * cNum c - qNum n ∧ 20 * cNum c - qNum n ≤ 20 := by
  decide

/-- `Layer: agnostic`.

Greedy confidence with one flip, in numerator units (`0` = confidence `0`,
`20` = confidence `1`): the score switches between `θ = 10/20` and `θ = 11/20`. -/
def flipScore (n : Fin 21) : ℤ := if (n : ℤ) ≤ 10 then 0 else 20

/-- `Layer: agnostic`.

Finite-difference quotient at step `h = 1/20` of the one-flip greedy score, on the integer
scale: since `flipScore` is expressed in `q`-numerator units, the quotient
`(q(θ+h) - q(θ)) / h` equals `flipScore (n+1) - flipScore n`. It is `20` exactly at the
flip `n = 10` and `0` at every other grid point: the direct term of a step score is
supported on the flip surface. (Nontrivial: a constant score, a different flip location,
or a different jump size all falsify this statement.) -/
theorem grid_direct_term_difference_quotient :
    ∀ n : Fin 20,
      flipScore (Fin.succ n) - flipScore (Fin.castSucc n)
        = if (n : ℤ) = 10 then 20 else 0 := by
  decide

/-- `Layer: agnostic`.

`ℚ` form of the range bound: `c - q ∈ [-1, 1]` for `c ∈ {0,1}` and `q = k/20`. -/
theorem grid_deriv_bound_rat (c : Bool) (k : Fin 21) :
    -(1 : ℚ) ≤ (cNum c : ℚ) - qOfNum (qNum k) ∧
      (cNum c : ℚ) - qOfNum (qNum k) ≤ 1 := by
  have h := grid_deriv_bound c k
  have h1 : (-(20 : ℤ) : ℚ) ≤ 20 * (cNum c : ℚ) - (qNum k : ℚ) := by
    exact_mod_cast h.1
  have h2 : (20 * (cNum c : ℚ) - (qNum k : ℚ)) ≤ 20 := by
    exact_mod_cast h.2
  simp only [qOfNum]
  push_cast at h1 h2 ⊢
  constructor <;> linarith

/-- `Layer: agnostic`.

`ℚ` form of the finite-difference quotient: dividing the confidence jump by the step
`h = 1/20` gives `20` at the flip `n = 10` and `0` elsewhere. -/
theorem grid_direct_term_difference_quotient_rat (n : Fin 20) :
    (qOfNum (flipScore (Fin.succ n)) - qOfNum (flipScore (Fin.castSucc n))) / (1 / 20)
      = if (n : ℤ) = 10 then (20 : ℚ) else 0 := by
  have h := grid_direct_term_difference_quotient n
  have h' : qOfNum (flipScore (Fin.succ n)) - qOfNum (flipScore (Fin.castSucc n))
      = (if (n : ℤ) = 10 then (20 : ℚ) else 0) / 20 := by
    have hq : ((flipScore (Fin.succ n) - flipScore (Fin.castSucc n) : ℤ) : ℚ)
        = (if (n : ℤ) = 10 then (20 : ℚ) else 0) := by
      rw [h]
      split_ifs <;> norm_num
    have hq' : (flipScore (Fin.succ n) : ℚ) - (flipScore (Fin.castSucc n) : ℚ)
        = (if (n : ℤ) = 10 then (20 : ℚ) else 0) := by
      push_cast at hq ⊢
      exact hq
    simp only [qOfNum]
    rw [← sub_div, hq']
  rw [h']
  by_cases hn : (n : ℤ) = 10 <;> simp [hn]

end Frontier.Grid

import Frontier.Grid.Params

/-!
# E3 variance grid checks

`Layer: agnostic` (grid/decision layer).

Integer-scaled decision facts behind the E3 witnesses of
`Frontier/Estimator/Variance.lean`:

* witness A compares the total variances `3/64` and `1/1600`; multiplying by
  `64 * 1600` gives the integer comparison `4800 > 64`;
* witness B compares `1/4` and `3/64`; multiplying by `64` gives `16 > 3`;
* `grid_cond_var_order` records the nonnegativity of the Bernoulli variance
  `q (1 - q) = n (20 - n) / 400` on the grid `q = n/20`, `n : Fin 21`.

All grid statements are decided in the kernel (`decide`) on `Fin`/`Bool`/`ℤ`; the `_rat`
corollaries translate the integer statements back to `ℚ` grids, in the style of
`Grid/BridgeGrid.lean`.
-/

namespace Frontier.Grid

/-- `Layer: agnostic`.

Integer-scaled witness A: `3/64 > 1/1600` after multiplying by `64 * 1600 = 102400`. -/
theorem grid_total_var_witness_A : (4800 : ℤ) > 64 := by
  decide

/-- `Layer: agnostic`.

Integer-scaled witness B: `1/4 > 3/64` after multiplying by `64`. -/
theorem grid_total_var_witness_B : (16 : ℤ) > 3 := by
  decide

/-- `Layer: agnostic`.

The Bernoulli variance `q (1 - q)` at `q = n/20` is nonnegative on the whole grid,
written without denominators: `0 ≤ n * (20 - n)`. -/
theorem grid_cond_var_order : ∀ n : Fin 21, (0 : ℤ) ≤ (n : ℤ) * (20 - n) := by
  decide

/-- `Layer: agnostic`.

Closed form of the grid Bernoulli variance: `n * (20 - n) = 100 - (n - 10)^2`, with the
maximum `100` at `n = 10` (`q = 1/2`). -/
theorem grid_total_var_order_closed_form :
    ∀ n : Fin 21, (n : ℤ) * (20 - n) = 100 - ((n : ℤ) - 10) ^ 2 := by
  decide

/-- `Layer: agnostic`.

The strict domain boundary of `0 ≤ n * (20 - n)` is touched by grid points: `n = 0` and
`n = 20` (that is, `q = 0` and `q = 1`) give equality. -/
theorem grid_total_var_order_boundary_attained :
    (0 : ℤ) * (20 - 0) = 0 ∧ (20 : ℤ) * (20 - 20) = 0 := by
  decide

/-- `ℚ` form of witness A: `3/64 > 1/1600`, the cross-multiplied grid statement
`4800 > 64` divided by `102400`. -/
theorem grid_total_var_witness_A_rat : (3 : ℚ) / 64 > 1 / 1600 := by
  have h : ((4800 : ℤ) : ℚ) > ((64 : ℤ) : ℚ) := by
    exact_mod_cast grid_total_var_witness_A
  have h1 : (3 : ℚ) / 64 * 102400 = 4800 := by norm_num
  have h2 : (1 : ℚ) / 1600 * 102400 = 64 := by norm_num
  nlinarith

/-- `ℚ` form of witness B: `1/4 > 3/64`, the cross-multiplied grid statement `16 > 3`
divided by `64`. -/
theorem grid_total_var_witness_B_rat : (1 : ℚ) / 4 > 3 / 64 := by
  have h : ((16 : ℤ) : ℚ) > ((3 : ℤ) : ℚ) := by
    exact_mod_cast grid_total_var_witness_B
  have h1 : (1 : ℚ) / 4 * 64 = 16 := by norm_num
  have h2 : (3 : ℚ) / 64 * 64 = 3 := by norm_num
  nlinarith

/-- `ℚ` form of the grid variance order, on the rational grid `q = qNum k / 20`:
`0 ≤ q (1 - q)`. -/
theorem grid_cond_var_order_rat (k : Fin 21) :
    (0 : ℚ) ≤ qOfNum (qNum k) * (1 - qOfNum (qNum k)) := by
  have h := grid_cond_var_order k
  have h' : (0 : ℚ) ≤ (k : ℚ) * (20 - (k : ℚ)) := by
    have hc : ((0 : ℤ) : ℚ) ≤ (((k : ℤ) * (20 - (k : ℤ)) : ℤ) : ℚ) := by
      exact_mod_cast h
    push_cast at hc
    exact hc
  simp only [qOfNum, qNum]
  push_cast
  nlinarith

/-- `ℚ` form of the closed form: `q (1 - q) = (100 - (k - 10)^2) / 400` on the grid. -/
theorem grid_total_var_order_closed_form_rat (k : Fin 21) :
    qOfNum (qNum k) * (1 - qOfNum (qNum k)) = (100 - ((k : ℚ) - 10) ^ 2) / 400 := by
  simp only [qOfNum, qNum]
  push_cast
  ring

/-- `ℚ` form of boundary attainment: `q (1 - q) = 0` at `q = 0` and `q = 1`. -/
theorem grid_total_var_order_boundary_attained_rat :
    qOfNum (qNum 0) * (1 - qOfNum (qNum 0)) = 0 ∧
    qOfNum (qNum 20) * (1 - qOfNum (qNum 20)) = 0 := by
  constructor <;> simp [qOfNum, qNum]

/-- `ℚ` form of the maximum: `q (1 - q) = 1/4` at `q = 1/2` (`k = 10`). -/
theorem grid_total_var_order_max_attained_rat :
    qOfNum (qNum 10) * (1 - qOfNum (qNum 10)) = 1 / 4 := by
  simp [qOfNum, qNum]
  norm_num

end Frontier.Grid

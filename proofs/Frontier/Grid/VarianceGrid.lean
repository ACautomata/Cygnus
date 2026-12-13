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
  `q (1 - q) = n (20 - n) / 400` on the grid `q = n/20`, `n : Fin 21`;
* `grid_total_variance_2x2` is the full-variance decomposition on the `2 × 2` grid with
  branch masses `(a, 20-a, b, 20-b) / 40` (including zero-mass branches), and
  `grid_cond_var_strict_order` is the strict positivity of the two-label within-group
  variance `(a - b)^2` at the integer scale `1600`.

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

The full-variance decomposition on the `2 × 2` grid: the space is
`Fin 2 × Fin 2` (`y`-group × branch), the branch weights are
`(a, 20-a, b, 20-b) / 40` for `a b : Fin 21`, and `X` is the branch-correctness
indicator (`0` on branch `0`, `1` on branch `1`). Writing all four variance terms at the
integer scale `1600`:
`1600 * Var(X) = 1600 * (within-group part) + 1600 * (between-group part)`, i.e.
`(a+b)(40-a-b) = 2 (a(20-a) + b(20-b)) + (b-a)^2`. The grid includes the boundary
`a = 0`, `a = 20` (a zero-mass branch in the first group) and likewise for `b`; no
division by a slice mass is taken, so those points are covered. -/
theorem grid_total_variance_2x2 :
    ∀ a b : Fin 21,
      (qNum a + qNum b) * (40 - qNum a - qNum b)
        = 2 * (qNum a * (20 - qNum a) + qNum b * (20 - qNum b))
          + (qNum b - qNum a) ^ 2 := by
  decide

/-- `Layer: agnostic`.

The strict order of the within-group (conditional) variance on the grid: two labels
`a/20 ≠ b/20` with equal branch mass (`10/20` each) have scaled within-group variance
`1600 · Var = (a - b)^2 > 0`. The equal-mass two-label slice is the instance used by
`est_label_arm_cond_var_pos`. -/
theorem grid_cond_var_strict_order :
    ∀ a b : Fin 21, a ≠ b → (0 : ℤ) < (qNum a - qNum b) ^ 2 := by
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

/-- `Layer: agnostic`.

`ℚ` form of witness A: `3/64 > 1/1600`, the cross-multiplied grid statement
`4800 > 64` divided by `102400`. -/
theorem grid_total_var_witness_A_rat : (3 : ℚ) / 64 > 1 / 1600 := by
  have h : ((4800 : ℤ) : ℚ) > ((64 : ℤ) : ℚ) := by
    exact_mod_cast grid_total_var_witness_A
  have h1 : (3 : ℚ) / 64 * 102400 = 4800 := by norm_num
  have h2 : (1 : ℚ) / 1600 * 102400 = 64 := by norm_num
  nlinarith

/-- `Layer: agnostic`.

`ℚ` form of witness B: `1/4 > 3/64`, the cross-multiplied grid statement `16 > 3`
divided by `64`. -/
theorem grid_total_var_witness_B_rat : (1 : ℚ) / 4 > 3 / 64 := by
  have h : ((16 : ℤ) : ℚ) > ((3 : ℤ) : ℚ) := by
    exact_mod_cast grid_total_var_witness_B
  have h1 : (1 : ℚ) / 4 * 64 = 16 := by norm_num
  have h2 : (3 : ℚ) / 64 * 64 = 3 := by norm_num
  nlinarith

/-- `Layer: agnostic`.

`ℚ` form of the grid variance order, on the rational grid `q = qNum k / 20`:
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

/-- `Layer: agnostic`.

`ℚ` form of the `2 × 2` full-variance decomposition, with the grid mass numerators
`q_a = qNum a / 20` and `q_b = qNum b / 20` (each group has branch masses `q_a, 1 - q_a`
and `q_b, 1 - q_b`; `X` is the branch indicator). The identity is the scale-normalized
version of `grid_total_variance_2x2` (the integer identity divided by `400`). -/
theorem grid_total_variance_2x2_rat (a b : Fin 21) :
    (qOfNum (qNum a) + qOfNum (qNum b))
        * (2 - qOfNum (qNum a) - qOfNum (qNum b))
      = 2 * (qOfNum (qNum a) * (1 - qOfNum (qNum a))
          + qOfNum (qNum b) * (1 - qOfNum (qNum b)))
        + (qOfNum (qNum b) - qOfNum (qNum a)) ^ 2 := by
  have h := grid_total_variance_2x2 a b
  have h' : (((qNum a + qNum b) * (40 - qNum a - qNum b) : ℤ) : ℚ)
      = ((2 * (qNum a * (20 - qNum a) + qNum b * (20 - qNum b))
          + (qNum b - qNum a) ^ 2 : ℤ) : ℚ) := by
    exact_mod_cast h
  simp only [qOfNum, qNum] at h' ⊢
  push_cast at h' ⊢
  nlinarith

/-- `Layer: agnostic`.

`ℚ` form of the strict order of the within-group variance: for distinct grid labels
`a/20 ≠ b/20`, the scaled two-label slice variance `(q_a - q_b)^2` is positive. -/
theorem grid_cond_var_strict_order_rat (a b : Fin 21) (h : a ≠ b) :
    (0 : ℚ) < (qOfNum (qNum b) - qOfNum (qNum a)) ^ 2 := by
  have hint := grid_cond_var_strict_order a b h
  have h' : (0 : ℚ) < (((qNum a - qNum b) ^ 2 : ℤ) : ℚ) := by
    exact_mod_cast hint
  simp only [qOfNum, qNum] at h' ⊢
  push_cast at h' ⊢
  nlinarith

/-- `Layer: agnostic`.

`ℚ` form of the closed form: `q (1 - q) = (100 - (k - 10)^2) / 400` on the grid. -/
theorem grid_total_var_order_closed_form_rat (k : Fin 21) :
    qOfNum (qNum k) * (1 - qOfNum (qNum k)) = (100 - ((k : ℚ) - 10) ^ 2) / 400 := by
  simp only [qOfNum, qNum]
  push_cast
  ring

/-- `Layer: agnostic`.

`ℚ` form of boundary attainment: `q (1 - q) = 0` at `q = 0` and `q = 1`. -/
theorem grid_total_var_order_boundary_attained_rat :
    qOfNum (qNum 0) * (1 - qOfNum (qNum 0)) = 0 ∧
    qOfNum (qNum 20) * (1 - qOfNum (qNum 20)) = 0 := by
  constructor <;> simp [qOfNum, qNum]

/-- `Layer: agnostic`.

`ℚ` form of the maximum: `q (1 - q) = 1/4` at `q = 1/2` (`k = 10`). -/
theorem grid_total_var_order_max_attained_rat :
    qOfNum (qNum 10) * (1 - qOfNum (qNum 10)) = 1 / 4 := by
  simp [qOfNum, qNum]
  norm_num

end Frontier.Grid

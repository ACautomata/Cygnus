import Frontier.Grid.Params

/-!
# E4 grid: baseline scaling factors

`Layer: agnostic` (grid/decision layer).

The group sizes are `K ∈ {2, 4, 8}` (`kOf`). With the reference on-diagonal term
`g = 3/8`, the self-inclusive scaling factor `(1 - 1/K) · g = 3(K-1)/(8K)` has the
integer form `eNum i / dNum i`, while the leave-one-out factor is `g = 3/8 = lNum i / dNum i`.
All tables share the denominator `dNum i = 8 · kOf i`, so a strict inequality of
numerators is a strict inequality of the factors.

Every statement is a kernel check on the integer tables and is **not** a tautology: the
tables encode the E4 factors at the three group sizes, and replacing the scaling law
(swapping `eNum` for `lNum`, or changing a table entry) falsifies the propositions.

The E6 truncation check is likewise integer-scaled: the ideal integer weight
`n + 2` (`n : Fin 5`, so weights `2..6`) clipped at level `1` is `1`, strictly below
the ideal weight for every grid point.
-/

namespace Frontier.Grid

/-- Numerator of the self-inclusive scaling factor `(1 - 1/K) · g` at `g = 3/8`:
`3(K-1)` for `K ∈ {2, 4, 8}`. -/
abbrev eNum : Fin 3 → ℤ := ![3, 9, 21]

/-- Common denominator `8K` of the E4 factors for `K ∈ {2, 4, 8}`. -/
abbrev dNum : Fin 3 → ℤ := ![16, 32, 64]

/-- Numerator of the leave-one-out factor `g = 3/8` expressed over `dNum`: `3K`. -/
abbrev lNum : Fin 3 → ℤ := ![6, 12, 24]

/-- `Layer: agnostic`.

Cross-multiplied form of the self-inclusive scaling identity: for every `K ∈ {2, 4, 8}`,
`(1 - 1/K) · (3/8) = eNum/dNum`, checked on the integer tables:

`(8K) · eNum = 3 · (K - 1) · dNum`.

The three grid values are `3/16`, `9/32`, `21/64`; all are strictly below `g = 3/8`. -/
theorem grid_baseline_factor :
    ∀ i : Fin 3, (8 * kOf i) * eNum i = 3 * (kOf i - 1) * dNum i := by
  decide

/-- `Layer: agnostic`.

Leave-one-out factor: for every `K ∈ {2, 4, 8}` the LOO factor equals `g = 3/8`
(`8 · lNum = 3 · dNum`), and the self-inclusive factor is strictly below `3/8` after
cross-multiplication (`8 · eNum < 3 · dNum`, the grid form of
`(1 - 1/K) · g < g`). The strict inequality is exactly what distinguishes scaling by
`(K-1)/K` from not scaling: replacing the self-inclusive table `eNum` by the unscaled
one `lNum` falsifies it. -/
theorem grid_loo_factor :
    ∀ i : Fin 3, 8 * lNum i = 3 * dNum i ∧ 8 * eNum i < 3 * dNum i := by
  decide

/-- `Layer: agnostic`.

E6 on the integer grid: clipping the ideal integer weight `n + 2` (`n : Fin 5`) at level
`1` yields `1`, which differs from `n + 2` at every grid point. Truncation therefore
changes the estimator, and no unbiasedness statement of E4 transfers to the truncated
estimator. -/
theorem grid_tis_truncation :
    ∀ n : Fin 5, min ((n : ℤ) + 2) 1 = 1 ∧ min ((n : ℤ) + 2) 1 ≠ (n : ℤ) + 2 := by
  decide

/-- `Layer: agnostic`.

`ℚ` form of the self-inclusive grid factors: `eNum/dNum = (1 - 1/K) · (3/8)`. -/
theorem grid_baseline_factor_rat (i : Fin 3) :
    (eNum i : ℚ) / (dNum i : ℚ) = (1 - 1 / (kOf i : ℚ)) * (3 / 8) := by
  fin_cases i <;> norm_num [eNum, dNum, kOf]

/-- `Layer: agnostic`.

`ℚ` form of the leave-one-out grid check: the LOO factor is `3/8` and strictly
exceeds the self-inclusive factor at every `K ∈ {2, 4, 8}`. -/
theorem grid_loo_factor_rat (i : Fin 3) :
    (lNum i : ℚ) / (dNum i : ℚ) = 3 / 8 ∧ (eNum i : ℚ) / (dNum i : ℚ) < 3 / 8 := by
  fin_cases i <;> norm_num [eNum, lNum, dNum, kOf]

/-- `Layer: agnostic`.

`ℚ` form of the E6 grid check: `min ((n : ℚ) + 2) 1 = 1 ≠ (n : ℚ) + 2`. -/
theorem grid_tis_truncation_rat (n : Fin 5) :
    min ((n : ℚ) + 2) 1 = 1 ∧ min ((n : ℚ) + 2) 1 ≠ (n : ℚ) + 2 := by
  fin_cases n <;> norm_num [min_def]

end Frontier.Grid

import Mathlib

/-!
# Grid parameters (frozen by ticket #58)

`Layer: agnostic` (grid/decision layer).

The grid is the rational lattice `q = k/20` for `k : Fin 21` (so `q = 1` is included),
with `c ∈ {false, true}`. Rational arithmetic is not reducible by `decide`, so every grid
statement is written on the **integer scale** `800` (the lcm of the reward denominators),
and every grid check runs in the kernel via `decide` (no VM-level decision procedure is used).

The group-size scale `kOf : Fin 3 → ℤ` records `K ∈ {2, 4, 8}` for later tickets.
-/

namespace Frontier.Grid

/-- Denominator of the rational grid. -/
abbrev den : ℤ := 20

/-- The reward scale: the lcm of the denominators of the reward terms, so that every
reward identity and bound on the grid is an integer statement. -/
abbrev rewardScale : ℤ := 800

/-- Half of the reward scale: the integer form of the protocol reward floor `1/2`. -/
abbrev halfScale : ℤ := 400

/-- Grid numerator of `q`: `q = qNum n / 20`. -/
abbrev qNum (k : Fin 21) : ℤ := (k : ℤ)

/-- Statement-level bridge from a grid numerator to the rational grid point `k/20`. -/
abbrev qOfNum (z : ℤ) : ℚ := (z : ℚ) / 20

/-- Integer indicator of correctness. -/
abbrev cNum : Bool → ℤ := fun b => if b then 1 else 0

/-- Group-size scale `K ∈ {2, 4, 8}` (reserved for tickets #60+). -/
abbrev kOf : Fin 3 → ℤ := ![2, 4, 8]

-- Grid cardinalities (kernel evaluation, `#eval` output recorded in the README).
#eval (Finset.range 21).card
#eval (Finset.range 21).card * 2 * 3

end Frontier.Grid

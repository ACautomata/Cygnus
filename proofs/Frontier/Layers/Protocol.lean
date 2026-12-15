import Mathlib

/-!
# Protocol / mechanism level reward function

`Layer: L2` (protocol-level; referenced by the mechanism layer of ticket #61).

The reward function below is a *protocol fact*: a formatted answer whose confidence is
`q` and whose correctness indicator is `c` receives `1/2 + c/2 + (1 - (c - q)^2)/2`, i.e.
the point `1` plus a Brier-style term; an unformatted answer receives `0`.

Format validity is an abstract `Bool` here. The mechanism ticket (#61) references the
protocol's format predicate and imputation rule as facts; this package does not formalize
the regular expression or the answer parser (explicit formalization boundary).
-/

namespace Frontier

/-- The mechanism-level reward of one scored attempt.

`formatValid` is the protocol's format predicate; `c : ℚ` is the correctness indicator
(`0` or `1`); `q : ℚ` is the reported confidence. -/
def rewardOf (formatValid : Bool) (c q : ℚ) : ℚ :=
  if formatValid then 1 / 2 + c / 2 + (1 - (c - q) ^ 2) / 2 else 0

/-- A format-valid attempt uses the Brier-shaped reward. -/
@[simp] theorem rewardOf_true (c q : ℚ) :
    rewardOf true c q = 1 / 2 + c / 2 + (1 - (c - q) ^ 2) / 2 := rfl

/-- A format-invalid attempt scores zero. -/
@[simp] theorem rewardOf_false (c q : ℚ) : rewardOf false c q = 0 := rfl

end Frontier

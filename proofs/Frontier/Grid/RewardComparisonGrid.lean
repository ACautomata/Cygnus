import Frontier.Layers.Protocol

/-!
# T3: kernel-checked extra-Brier-weight inversion

On the frozen six-atom law `reward-brier-weight-inversion.json`, the paper
shape (extra weight `0`) chooses answer `b` (expected reward `27/25`) over
answer `a` (`17/16`).  Extra weight `1` changes the ranking to answer `a`
(expected reward `1`) over `b` (`24/25`), while the accuracy order is still
`b` (`2/5`) strictly above `a` (`1/4`).  Thus increasing the Brier weight
changes the static joint ranking but preserves a strict accuracy inversion.
-/

namespace Frontier.Grid

/-- Expected Brier reward with extra weight `w` at honest rate `p`. -/
def brierExtraHonest (w p : ℚ) : ℚ := 1 + (p - (1 + w) * (p * (1 - p))) / 2

/-- `Layer: finite grid` (extra Brier weight creates a strict inversion). -/
theorem grid_t3_brier_extra_weight_inversion :
    (brierExtraHonest 0 (1 / 2) = 9 / 8) ∧
    (brierExtraHonest 0 (2 / 5) = 27 / 25) ∧
    ((1 / 2 : ℚ) * 1 + (1 / 2 : ℚ) * brierExtraHonest 0 (1 / 2) = 17 / 16) ∧
    ((27 / 25 : ℚ) > 17 / 16) ∧
    (brierExtraHonest 1 (1 / 2) = 1) ∧
    (brierExtraHonest 1 (2 / 5) = 24 / 25) ∧
    ((1 / 2 : ℚ) * 1 + (1 / 2 : ℚ) * brierExtraHonest 1 (1 / 2) = 1) ∧
    ((24 / 25 : ℚ) < 1) ∧
    ((1 / 4 : ℚ) < 2 / 5) := by
  norm_num [brierExtraHonest]

end Frontier.Grid

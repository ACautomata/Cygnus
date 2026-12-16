import Frontier.Audit.InformationState
import Frontier.Grid.Params

/-!
# T1 information-state witnesses on the integer grid

`Layer: agnostic` (kernel-checked finite witnesses).

Rational arithmetic is not reducible by `decide`, so every integer witness is stated on
the integer scale `scale = 288` (`= 4 * 72`, clearing all denominators in the three T1
witnesses) and checked in the kernel via `decide`. The `_rat` corollaries translate the
checked facts back to `ℚ` and connect them to `Frontier.rewardOf`.
-/

namespace Frontier.Grid

/-- Integer scale clearing all reward and Brier denominators in T1 witnesses. -/
abbrev t1Scale : ℤ := 288

/-- `Layer: agnostic`.

Deterministic verifier witness: segments `y1` (weight `1/2`, `c_det = 1`) and
`y0` (weight `1/2`, `c_det = 0`), reporting `q = c_det`. On scale `288`, both
weighted conditional Brier risks vanish, and since
`288 * (1/2) * (1 + c*q - q^2/2) = 72 * (2 + 2*c*q - q^2)`, the expected paper
reward `5/4` becomes `216 + 144 = 360`. -/
theorem grid_t1_det_verifier_witness :
    (144 * ((1 : ℤ) - 1) ^ 2 + 144 * ((0 : ℤ) - 0) ^ 2 = 0)
      ∧ (72 * (2 + 2 * 1 * 1 - 1 ^ 2) + 72 * (2 + 2 * 0 * 0 - 0 ^ 2) = 360) := by
  decide

/-- `Layer: agnostic`.

Stochastic latent-correctness properness witness: segments `y_half` (weight `1/2`,
`p_cond = 1/2`, `q = 1/2`) and `y_third` (weight `1/2`, `p_cond = 1/3`, `q = 1/3`).
On scale `288`, the weighted slice risks `(1/2)*288*(1/4) = 36` and
`(1/2)*288*(2/9) = 32` sum to `68 = 288 * (17/72)`. Since
`288 * (1 + c*q - q^2/2) = 288 + 288*c*q - 144*q^2`, the unweighted scaled rewards
are `288 + 72 - 36 = 324` (`9/8`) and `288 + 32 - 16 = 304` (`19/18`), so the
equal-weight expectation `157/144` is `(324 + 304) / 2 = 314`. -/
theorem grid_t1_stochastic_properness_witness :
    ((36 : ℤ) + 32 = 68)
      ∧ ((288 + 72 - 36) + (288 + 32 - 16) = 2 * 314) := by
  decide

/-- `Layer: agnostic`.

Marginal-not-conditional counterexample: segments with conditional rates `1/2` and
`1/3`, both reporting constant `q = 1/2`. On scale `288`, both weighted slice risks
equal `36` (total `72 = 288 * 1/4`), whereas the minimum conditional risks sum to
`68`, leaving excess risk `72 - 68 = 4 = 288 * (1/72) > 0`. The unweighted scaled
rewards are `288 + 72 - 36 = 324` and `288 + 48 - 36 = 300` (`25/24`), giving
expected paper reward `(324 + 300) / 2 = 312 = 288 * (13/12)`. -/
theorem grid_t1_marginal_not_conditional_witness :
    ((36 : ℤ) + 36 = 72)
      ∧ (72 - 68 = 4)
      ∧ (4 : ℤ) > 0
      ∧ ((288 + 72 - 36) + (288 + 48 - 36) = 2 * 312) := by
  decide

/-- `Layer: agnostic`.

`ℚ` bridge for the deterministic verifier witness through `rewardOf`. -/
theorem grid_t1_det_verifier_witness_rat :
    (1 / 2 : ℚ) * (1 - 1) ^ 2 + (1 / 2 : ℚ) * (0 - 0) ^ 2 = 0
      ∧ (1 / 2 : ℚ) * rewardOf true 1 1 + (1 / 2 : ℚ) * rewardOf true 0 0 = 5 / 4 := by
  norm_num [rewardOf]

/-- `Layer: agnostic`.

`ℚ` bridge for the stochastic properness witness through `rewardOf`. -/
theorem grid_t1_stochastic_properness_witness_rat :
    (1 / 2 : ℚ) * ((1 / 2 : ℚ) * (1 - (1 / 2 : ℚ)) ^ 2 + (1 / 2 : ℚ) * (0 - (1 / 2 : ℚ)) ^ 2)
      + (1 / 2 : ℚ) * ((1 / 3 : ℚ) * (1 - (1 / 3 : ℚ)) ^ 2 + (2 / 3 : ℚ) * (0 - (1 / 3 : ℚ)) ^ 2)
      = 17 / 72
      ∧ (1 / 2 : ℚ) * ((1 / 2 : ℚ) * rewardOf true 1 (1 / 2)
          + (1 / 2 : ℚ) * rewardOf true 0 (1 / 2))
        + (1 / 2 : ℚ) * ((1 / 3 : ℚ) * rewardOf true 1 (1 / 3)
          + (2 / 3 : ℚ) * rewardOf true 0 (1 / 3)) = 157 / 144 := by
  norm_num [rewardOf]

/-- `Layer: agnostic`.

`ℚ` bridge for the marginal-not-conditional witness: total risk `1/4` strictly
exceeds the irreducible conditional variance `17/72`, while the expected paper
reward is `13/12`. -/
theorem grid_t1_marginal_not_conditional_witness_rat :
    ((1 / 2 : ℚ) * (1 / 4) + (1 / 2 : ℚ) * (1 / 4))
        - ((1 / 2 : ℚ) * (1 / 4) + (1 / 2 : ℚ) * (2 / 9)) = 1 / 72
      ∧ (1 / 2 : ℚ) * ((1 / 2 : ℚ) * rewardOf true 1 (1 / 2)
          + (1 / 2 : ℚ) * rewardOf true 0 (1 / 2))
        + (1 / 2 : ℚ) * ((1 / 3 : ℚ) * rewardOf true 1 (1 / 2)
          + (2 / 3 : ℚ) * rewardOf true 0 (1 / 2)) = 13 / 12 := by
  norm_num [rewardOf]

end Frontier.Grid

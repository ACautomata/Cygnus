import Mathlib

/-! # T4 estimator witness: both gradient arms share squared SNR `25/28` -/
namespace Frontier.Grid

theorem grid_t4_snr_identity :
    (28 * (25 : ℤ) = 700) ∧ (112 * 25 = 4 * 700) ∧ ((160 : ℤ) ^ 2 = 25600)
      ∧ (25600 * 28 = 716800) ∧ (28 * 25600 = 1024 * 700) := by
  decide

end Frontier.Grid

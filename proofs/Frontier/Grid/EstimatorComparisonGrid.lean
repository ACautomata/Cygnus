import Mathlib

/-! # Integer-grid witness: both gradient arms share squared SNR `25/28`; finite `ℤ` arithmetic only. -/
namespace Frontier.Grid

/-- Integer identities behind the shared squared SNR `25/28` on scale `1024`. -/
theorem grid_t4_snr_identity :
    (28 * (25 : ℤ) = 700) ∧ (112 * 25 = 4 * 700) ∧ ((160 : ℤ) ^ 2 = 25600)
      ∧ (25600 * 28 = 716800) ∧ (28 * 25600 = 1024 * 700) := by
  decide

end Frontier.Grid

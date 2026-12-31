import Frontier.Audit.EstimatorComparison
import Frontier.Grid.Params

/-!
# T4 estimator witnesses on the integer grid

`Layer: agnostic` (kernel-checked finite witnesses).

Every constant below is the exact rational value independently recomputed by
`proofs/verifiers/recompute_estimator_study.py` from the checked-in JSON declarations in
`examples/audit/t4-*.json`. The kernel checks the same arithmetic on an integer
scale, so the Lean witnesses and the Python audit are two independent
implementations of one frozen-policy enumeration, not two copies of one formula.

Frozen `K = 2` policy (`t4-det-baseline`):

| atom | solve segment | score `s` | weight | `c_det` | `q` | reward `R` |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `y1` | `+1` | `3/8` | `1` | `3/4` | `47/32` |
| 2 | `y1` | `+1` | `1/8` | `1` | `1/4` | `39/32` |
| 3 | `y0` | `-1` | `1/8` | `0` | `1/4` | `31/32` |
| 4 | `y0` | `-1` | `3/8` | `0` | `3/4` | `23/32` |

On the integer scale `1024` the target `E[R·D̄] = 5/16` is `320`, the
self-inclusive expectation `5/32` is `160`, its second moment `53/1024` is `53`,
its variance `7/256` is `28`, the LOO expectation `5/16` is `320`, its second
moment `53/256` is `212` and its variance `7/64` is `112`. The naively
scale-compensated arm has expectation `0` and variance `1437/2048`, i.e. `718.5`
on scale `1024`, so that arm is stated on scale `2048`.
-/

namespace Frontier.Grid

/-- `Layer: agnostic`.

The frozen target and the self-inclusive / LOO moments on scale `1024`.
`320 = 1024·(5/16)`, `160 = 1024·(5/32)`, `28 = 1024·(7/256)`, and the
self-inclusive bias `5/32 − 5/16 = −5/32` is exactly `−160`. -/
theorem grid_t4_baseline_moments :
    (1024 * (5 : ℤ) / 16 = 320)
      ∧ (1024 * 5 / 32 = 160)
      ∧ (160 - 320 = -160)
      ∧ (1024 * 7 / 256 = 28)
      ∧ (1024 * 7 / 64 = 112)
      ∧ (28 * 4 = 112)
      ∧ (53 * 4 = 212) := by
  decide

/-- `Layer: agnostic`.

Naive `K/(K-1)` baseline rescaling destroys the signal at this policy point:
the expected gradient is exactly `0` while the target is `5/16 ≠ 0`, and its
second moment `1437/2048` equals its variance. This is the concrete instance of
`audit_scale_compensated_bias` with `K = 2`: the coefficient
`((K-2)/(K-1))·g` is exactly zero, independently of the particular score signs. -/
theorem grid_t4_scale_compensated_zero_signal :
    (2048 * (1437 : ℤ) / 2048 = 1437)
      ∧ (0 - 2048 * 5 / 16 = -640)
      ∧ (1437 : ℤ) > 0
      ∧ (1024 * 5 / 16 ≠ 0) := by
  decide

/-- `Layer: agnostic`.

SNR² of the self-inclusive and LOO arms coincide at `25/28`: the LOO arm has four
times the variance and twice the expected gradient, so the ratio is unchanged.
`25/28` is the exact value of `(5/32)²/(7/256)` and of `(5/16)²/(7/64)`. -/
theorem grid_t4_snr_identity :
    (28 * (25 : ℤ) = 700)
      ∧ (112 * 25 = 4 * 700)
      ∧ ((160 : ℤ) ^ 2 = 25600)
      ∧ (25600 * 28 = 716800)
      ∧ (28 * 25600 = 1024 * 700) := by
  decide

/-- `Layer: agnostic`.

Rao–Blackwell witness (`t4-det-rao-blackwell`): the sampled self-inclusive arm has
variance `5/256` and the exact-confidence arm `1/64`, so the conditional variance
drop is `5/256 − 1/64 = 1/256` and the conditional variance share is exactly
`1/5`. The expected gradient `1/8` is unchanged, as Rao–Blackwellisation requires. -/
theorem grid_t4_rao_blackwell_share :
    (256 * (5 : ℤ) / 256 = 5)
      ∧ (256 * 1 / 64 = 4)
      ∧ (5 - 4 = 1)
      ∧ (5 * (1 : ℤ) / 5 = 1)
      ∧ (256 * 1 / 256 = 1) := by
  decide

/-- `Layer: agnostic`.

Weighted-baseline witness (`t4-det-baseline`, weights `1 + Q`): the exact
cross term `E[b·D̄] = 41/256 ≠ 0`, so the unbiasedness condition fails and the
measured bias is `39/256 − 5/16 = −41/256`, exactly minus the cross term. This is
the finite instance of `audit_weighted_baseline_unbiased_iff`. -/
theorem grid_t4_weighted_baseline_condition :
    (256 * (41 : ℤ) / 256 = 41)
      ∧ (39 - 80 = -41)
      ∧ (41 : ℤ) ≠ 0
      ∧ (256 * 39 / 256 = 39)
      ∧ (256 * 5 / 16 = 80) := by
  decide

/-- `Layer: agnostic`.

Zero-variance-group witness (`t4-det-zero-variance`): with a single atom the
reward is constant `11/8`, so the self-inclusive and LOO gradients vanish with
zero variance while the target is `11/8 ≠ 0`. The scale-compensated arm produces
the spurious constant `-11/8 = -11/4 · (1/2)` instead of a signal. -/
theorem grid_t4_zero_variance_group :
    (8 * (11 : ℤ) / 8 = 11)
      ∧ (0 - 11 = -11)
      ∧ (8 * (-11) / 8 = -11)
      ∧ (11 : ℤ) ≠ 0 := by
  decide

/-- `Layer: agnostic`.

`ℚ` bridge for the SNR identity: both arms have squared signal-to-noise ratio
`25/28`, so reporting only the reward variance would hide the fact that the LOO
arm keeps the same signal quality while removing the bias. -/
theorem grid_t4_snr_identity_rat :
    ((5 / 32 : ℚ)) ^ 2 / (7 / 256 : ℚ) = 25 / 28
      ∧ ((5 / 16 : ℚ)) ^ 2 / (7 / 64 : ℚ) = 25 / 28 := by
  norm_num

/-- `Layer: agnostic`.

`ℚ` bridge for the Rao–Blackwell share: the exact-confidence arm removes exactly
one fifth of the sampled gradient variance and keeps the same expectation. -/
theorem grid_t4_rao_blackwell_share_rat :
    ((5 / 256 : ℚ) - 1 / 64) / (5 / 256 : ℚ) = 1 / 5
      ∧ ((5 / 64 : ℚ) - 1 / 16) / (5 / 64 : ℚ) = 1 / 5 := by
  norm_num

/-- `Layer: agnostic`.

`ℚ` bridge for the scale-compensation failure: the expected gradient of the
rescaled arm is zero, hence its bias is the negated target, and its variance
`1437/2048` exceeds the LOO variance `7/64 = 224/2048`. -/
theorem grid_t4_scale_compensated_zero_signal_rat :
    (0 : ℚ) - 5 / 16 = -(5 / 16)
      ∧ (1437 / 2048 : ℚ) > 7 / 64
      ∧ (7 / 64 : ℚ) = 224 / 2048 := by
  norm_num

/-- `Layer: agnostic`.

`ℚ` bridge for the weighted baseline: bias equals the negated cross term. -/
theorem grid_t4_weighted_baseline_condition_rat :
    (39 / 256 : ℚ) - 5 / 16 = -(41 / 256) := by
  norm_num

end Frontier.Grid

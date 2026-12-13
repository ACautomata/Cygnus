import Frontier.Layers.Protocol

/-!
# Mechanism-layer non-implication witnesses (M4)

`Layer: L2` (protocol/mechanism level).

Every statement in this file is a protocol/mechanism-level fact (协议事实). M1–M3 are
properties of the protocol reward and of the capacity/imputation rules. They do **not**
imply an advantage in risk, calibration, or accuracy. Each theorem below records one
explicit numeric witness: one protocol-level scoring configuration has the strictly
higher expected reward, while a summary proxy (the squared-error/Brier term, the
single-bucket calibration-gap proxy, or the accuracy of the batch) is not better for it.

The statements contain only numeric relations. They make no claim that any method is
better: a "worse" proxy for the higher-reward configuration is exactly the content of the
non-implication. The proxies are protocol/measurement facts, not formalizations of the
downstream metric pipeline: the Brier term is the single-outcome squared error, and the
ECE proxy is the one-bucket gap `|E Q - E C|`; the equal-width ECE binning is done on the
Python side and is not formalized here.
-/

namespace Frontier.Mechanism

/-- `Layer: L2` (protocol fact: 协议事实). Squared-error (Brier) term of one scored
attempt: `(q - c)^2`. -/
def brierTerm (c q : ℚ) : ℚ := (q - c) ^ 2

/-- `Layer: agnostic` (protocol fact: 协议事实). Single-bucket calibration-gap proxy
`|E Q - E C|` for a batch with mean confidence `qBar` and accuracy `cBar`. The protocol
ECE bins are a measurement-side fact and are not formalized here. -/
def eceProxy (qBar cBar : ℚ) : ℚ := |qBar - cBar|

/-- `Layer: L2` (protocol fact: 协议事实).

M4, Brier witness. Configuration A scores every attempt as correct with confidence `1/2`:
expected reward `11/8 = 1.375`, Brier term `1/4`. Configuration B is the half/half batch
(confidence `1` on correct, confidence `0` on incorrect): expected reward `5/4 = 1.25`,
Brier term `0`. The configuration with the strictly higher expected reward has the
strictly larger (worse) Brier term. -/
theorem mech_not_imply_brier_witness :
    rewardOf true 1 (1 / 2) > (1 / 2 : ℚ) * rewardOf true 1 1 + (1 / 2) * rewardOf true 0 0 ∧
    brierTerm 1 (1 / 2) > (1 / 2 : ℚ) * brierTerm 1 1 + (1 / 2) * brierTerm 0 0 := by
  unfold brierTerm rewardOf
  norm_num

/-- `Layer: L2` (protocol fact: 协议事实).

M4, calibration-proxy witness. Configuration A scores every attempt as correct with
confidence `1/2`: expected reward `11/8 = 1.375`, mean confidence `1/2`, accuracy `1`,
single-bucket gap `|1/2 - 1| = 1/2`. Configuration B is the half/half batch at confidence
`1/2`: expected reward `9/8 = 1.125`, mean confidence `1/2`, accuracy `1/2`, gap `0`. The
configuration with the strictly higher expected reward has the strictly larger gap. -/
theorem mech_not_imply_ece_witness :
    rewardOf true 1 (1 / 2) >
        (1 / 2 : ℚ) * rewardOf true 1 (1 / 2) + (1 / 2) * rewardOf true 0 (1 / 2) ∧
      eceProxy (1 / 2) 1 >
        eceProxy ((1 / 2 : ℚ) * (1 / 2) + (1 / 2) * (1 / 2))
          ((1 / 2 : ℚ) * 1 + (1 / 2) * 0) := by
  constructor
  · unfold rewardOf
    norm_num
  · unfold eceProxy
    have h1 : (1 / 2 : ℚ) - 1 = -(1 / 2) := by norm_num
    have h2 : ((1 / 2 : ℚ) * (1 / 2) + (1 / 2) * (1 / 2))
        - ((1 / 2 : ℚ) * 1 + (1 / 2) * 0) = 0 := by norm_num
    rw [h1, h2, abs_neg, abs_zero,
      abs_of_pos (by norm_num : (0 : ℚ) < 1 / 2)]
    norm_num

/-- `Layer: L2` (protocol fact: 协议事实).

M4, accuracy witness. Configuration A scores `99/100` of the attempts as correct with
confidence `1` and `1/100` as incorrect with confidence `0`: expected reward
`299/200 = 1.495`, accuracy `99/100`. Configuration B scores every attempt as correct
with confidence `1/2`: expected reward `11/8 = 1.375`, accuracy `1`. The configuration
with the strictly higher expected reward has the strictly lower accuracy. -/
theorem mech_not_imply_accuracy_witness :
    (99 / 100 : ℚ) * rewardOf true 1 1 + (1 / 100) * rewardOf true 0 0 >
        rewardOf true 1 (1 / 2) ∧
      (99 / 100 : ℚ) * 1 + (1 / 100) * 0 < 1 := by
  constructor
  · unfold rewardOf
    norm_num
  · norm_num

end Frontier.Mechanism

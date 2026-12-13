import Frontier.Grid.Params
import Frontier.Layers.Protocol
import Frontier.Bridge.RewardIdentity

/-!
# E2 bridge on the grid

`Layer: agnostic` (grid/decision layer).

Each statement is the integer-scaled (`800 = lcm` of the reward denominators) form of a
rational identity on the grid `q = n/20`, `n : Fin 21`. The `_rat` corollaries translate
the integer statements back to `ℚ` and connect them to the protocol-level `rewardOf`
(ticket #58 verifies this bridge pattern for later grid tickets).
-/

namespace Frontier.Grid

/-- `Layer: agnostic`.

Integer-scaled form of the reward bridge (`800 · reward = 800 + 40·c·n - n²`). -/
theorem grid_reward_bridge :
    ∀ (c : Bool) (n : Fin 21),
      halfScale + halfScale * cNum c + halfScale - (20 * cNum c - qNum n) ^ 2
        = rewardScale + 40 * cNum c * qNum n - qNum n ^ 2 := by
  decide

/-- `Layer: agnostic`.

Integer-scaled lower bound: the format-valid reward is at least `1/2` on the whole grid. -/
theorem grid_reward_ge_half :
    ∀ (c : Bool) (n : Fin 21),
      halfScale ≤ rewardScale + 40 * cNum c * qNum n - qNum n ^ 2 := by
  decide

/-- `Layer: agnostic`.

The bound `1/2` is attained at the witness `c = 0`, `q = 1` (`n = 20`). -/
theorem grid_reward_eq_half_at_witness :
    rewardScale + 40 * cNum false * qNum 20 - qNum 20 ^ 2 = halfScale := by
  decide

/-- `Layer: agnostic`.

`ℚ` form of the grid bridge, stated through the protocol reward function. -/
theorem grid_reward_bridge_rat (c : Bool) (k : Fin 21) :
    rewardOf true (cNum c : ℚ) (qOfNum (qNum k))
      = 1 + (cNum c : ℚ) * qOfNum (qNum k) - (qOfNum (qNum k)) ^ 2 / 2 := by
  have h := grid_reward_bridge c k
  have h' : (halfScale + halfScale * cNum c + halfScale - (20 * cNum c - qNum k) ^ 2 : ℚ)
      = (rewardScale + 40 * cNum c * qNum k - qNum k ^ 2 : ℚ) := by
    exact_mod_cast h
  simp only [rewardOf, ite_true, qOfNum, qNum, cNum] at h' ⊢
  push_cast at h' ⊢
  nlinarith [h']

/-- `Layer: agnostic`.

`ℚ` form of the grid lower bound: `rewardOf true c (k/20) ≥ 1/2`. -/
theorem grid_reward_ge_half_rat (c : Bool) (k : Fin 21) :
    (1 / 2 : ℚ) ≤ rewardOf true (cNum c : ℚ) (qOfNum (qNum k)) := by
  have hk0 : (0 : ℚ) ≤ (k : ℚ) := by exact_mod_cast Nat.zero_le k.val
  have hk1 : (k : ℚ) ≤ 20 := by
    have : k.val ≤ 20 := Nat.lt_succ_iff.mp k.isLt
    exact_mod_cast this
  cases c
  · simp only [rewardOf, ite_true, qOfNum, qNum, cNum]
    push_cast
    nlinarith
  · simp only [rewardOf, ite_true, qOfNum, qNum, cNum]
    push_cast
    nlinarith

/-- `Layer: agnostic`.

`ℚ` form of the attainment witness: at `c = 0`, `q = 1` the raw reward is `1/2`. -/
theorem grid_reward_eq_half_at_witness_rat :
    rewardOf true (cNum false : ℚ) (qOfNum (qNum 20)) = 1 / 2 := by
  simp only [rewardOf, ite_true, qOfNum, qNum, cNum]
  norm_num

end Frontier.Grid

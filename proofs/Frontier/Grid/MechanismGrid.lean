import Frontier.Grid.Params
import Frontier.Grid.BridgeGrid
import Frontier.Layers.Protocol
import Frontier.Mechanism.Reward

/-!
# Mechanism grid checks (M1–M3)

`Layer: agnostic` (grid/decision layer).

Integer-scaled grid checks for the mechanism rows M1–M3 of ticket #61. Every `grid_`
statement is a kernel-decided integer proposition on the grid `q = n/20`, `n : Fin 21`
(denominator scale `800`); every `_rat` corollary translates it back to `ℚ` and connects
it to `Frontier.Mechanism`. The grid is counterexample/decision evidence and does not
replace the universally quantified theorems of `Frontier/Mechanism/Reward.lean`.
-/

namespace Frontier.Grid

open Frontier.Mechanism

/-- `Layer: agnostic` (grid/decision layer).

M1 on the grid: the format-valid reward is at least `1/2` (`halfScale/rewardScale`) for
every `c ∈ {false, true}` and `q = n/20`, `n ∈ Fin 21`.

This is an alias of `grid_reward_ge_half` of `Grid/BridgeGrid.lean` (the two statements
are identical): the public M1 name is kept without duplicating the proof. -/
theorem grid_mech_reward_ge_half :
    ∀ (c : Bool) (n : Fin 21),
      halfScale ≤ rewardScale + 40 * cNum c * qNum n - qNum n ^ 2 :=
  grid_reward_ge_half

/-- `Layer: agnostic` (grid/decision layer). `ℚ` form of `grid_mech_reward_ge_half`. -/
theorem grid_mech_reward_ge_half_rat (c : Bool) (n : Fin 21) :
    (1 / 2 : ℚ) ≤ rewardOf true (cNum c : ℚ) (qOfNum (qNum n)) := by
  refine mech_reward_ge_half_of_format_valid _ _ ?_ ?_ ?_
  · cases c <;> simp [cNum]
  · simp only [qOfNum, qNum]
    positivity
  · simp only [qOfNum, qNum]
    push_cast
    have h : (n : ℚ) ≤ 20 := by exact_mod_cast Nat.lt_succ_iff.mp n.isLt
    exact (div_le_one (by norm_num : (0 : ℚ) < 20)).mpr h

/-- `Layer: agnostic` (grid/decision layer).

M1 on the grid, invalid branch: the format-invalid reward is `0` at every grid point.

**Definition expansion / protocol anchor — not counted as a nontrivial grid check.**
The proposition is `if false then X else 0 = 0`, which holds for every `c` and `n`
regardless of the reward expression `X`; it records the second (invalid) branch of the
protocol reward and nothing more. The nontrivial two-sided grid check of M1 is
`grid_format_valid_invalid_gap` below. -/
theorem grid_format_invalid_zero :
    ∀ (c : Bool) (n : Fin 21),
      (if false then (rewardScale + 40 * cNum c * qNum n - qNum n ^ 2) else 0) = (0 : ℤ) := by
  decide

/-- `Layer: agnostic` (grid/decision layer).

M1 on the grid, two-sided form: the gap between the format-valid branch and the
format-invalid branch (`0`) is at least `1/2` (`halfScale`) at every grid point, i.e.
`R_valid - R_invalid ≥ 1/2` for `c ∈ {false, true}` and `q = n/20`, `n ∈ Fin 21`.
Unlike `grid_format_invalid_zero`, this proposition depends on the reward expression, so
it is the nontrivial grid check of M1. -/
theorem grid_format_valid_invalid_gap :
    ∀ (c : Bool) (n : Fin 21),
      halfScale ≤ (rewardScale + 40 * cNum c * qNum n - qNum n ^ 2) - 0 := by
  decide

/-- `Layer: agnostic` (grid/decision layer).

`ℚ` form of the two-sided M1 grid check:
`rewardOf true c (n/20) - rewardOf false c (n/20) ≥ 1/2` on the whole grid. -/
theorem grid_format_valid_invalid_gap_rat (c : Bool) (n : Fin 21) :
    (1 / 2 : ℚ) ≤ rewardOf true (cNum c : ℚ) (qOfNum (qNum n))
      - rewardOf false (cNum c : ℚ) (qOfNum (qNum n)) := by
  have h := grid_format_valid_invalid_gap c n
  have h' : ((halfScale : ℤ) : ℚ)
      ≤ (((rewardScale + 40 * cNum c * qNum n - qNum n ^ 2) - 0 : ℤ) : ℚ) := by
    exact_mod_cast h
  have hk0 : (0 : ℚ) ≤ (n : ℚ) := by exact_mod_cast Nat.zero_le n.val
  have hk1 : (n : ℚ) ≤ 20 := by
    have : n.val ≤ 20 := Nat.lt_succ_iff.mp n.isLt
    exact_mod_cast this
  simp only [rewardOf, ite_true, qOfNum, qNum, cNum, rewardScale, halfScale] at h' ⊢
  push_cast at h' ⊢
  cases c <;> norm_num at h' ⊢ <;> nlinarith

/-- `Layer: agnostic` (grid/decision layer). `ℚ` form of `grid_format_invalid_zero`,
stated through the protocol reward function. -/
theorem grid_format_invalid_zero_rat (c : Bool) (n : Fin 21) :
    rewardOf false (cNum c : ℚ) (qOfNum (qNum n)) = 0 :=
  rewardOf_false _ _

/-- `Layer: agnostic` (grid/decision layer).

M3 on the grid with budget `L = 40` and overhead `t = 1`: every integer solve length
`l ∈ Fin 41` that exceeds `L - t = 39` is at most `L = 40`.

The boundary point `ℓ = L - t = 39` itself is covered by
`grid_capacity_below_boundary` below: there both capacities hold. -/
theorem grid_capacity_domain :
    ∀ l : Fin 41, (39 : ℤ) < (l : ℤ) → (l : ℤ) ≤ 40 := by
  decide

/-- `Layer: agnostic` (grid/decision layer).

M3 on the grid, boundary point: every solve length `l ∈ Fin 41` with `l ≤ L - t = 39`
satisfies `l + 1 ≤ 40`, i.e. it clears the RLCR capacity `ℓ + t ≤ L` as well as the
rubric-rlcr capacity `ℓ ≤ L`. Together with `grid_capacity_domain` this quantifies the
whole grid: `ℓ = 39` (both capacities hold) and `ℓ = 40` (only the rubric-rlcr capacity
holds) are the two sides of the boundary. -/
theorem grid_capacity_below_boundary :
    ∀ l : Fin 41, (l : ℤ) ≤ 39 → (l : ℤ) + 1 ≤ 40 := by
  decide

/-- `Layer: agnostic` (grid/decision layer).

`ℚ` form of `grid_capacity_below_boundary`: on the grid, `ℓ ≤ 39` implies the RLCR
capacity `solveFits 40 1 ℓ`. -/
theorem grid_capacity_below_boundary_rat (l : Fin 41) (h : (l : ℚ) ≤ 39) :
    solveFits 40 1 l := by
  have hz : (l : ℤ) ≤ 39 := by exact_mod_cast h
  have h40 : (l : ℤ) + 1 ≤ 40 := grid_capacity_below_boundary l hz
  change (l : ℕ) + 1 ≤ 40
  exact_mod_cast h40

/-- `Layer: agnostic` (grid/decision layer). `ℚ` form of `grid_capacity_domain`: every
solve length above `39` satisfies the rubric-rlcr capacity `ℓ ≤ 40` and violates the RLCR
capacity `ℓ + 1 ≤ 40`. -/
theorem grid_capacity_domain_rat (l : Fin 41) (h : (39 : ℚ) < (l : ℚ)) :
    solveFitsRubric 40 l ∧ ¬ solveFits 40 1 l := by
  have hz : (39 : ℤ) < (l : ℤ) := by exact_mod_cast h
  have h40 : (l : ℤ) ≤ 40 := grid_capacity_domain l hz
  have hle : l ≤ 40 := by exact_mod_cast h40
  refine ⟨hle, ?_⟩
  intro hfit
  omega

/-- `Layer: agnostic` (grid/decision layer).

M3 sensitivity on the grid: after RLCR is granted the budget `L + t = 41`, every solve
length `l ∈ Fin 41` with `l ≤ 40` satisfies `l + 1 ≤ 41`. -/
theorem grid_capacity_sensitivity :
    ∀ l : Fin 41, (l : ℤ) ≤ 40 → (l : ℤ) + 1 ≤ 41 := by
  decide

/-- `Layer: agnostic` (grid/decision layer). `ℚ` form of `grid_capacity_sensitivity`:
the discrepancy domain is empty at the raised budget. -/
theorem grid_capacity_sensitivity_rat (l : Fin 41) (h : solveFitsRubric 40 l) :
    solveFits 41 1 l := by
  have hz : (l : ℤ) ≤ 40 := by exact_mod_cast h
  have h41 : (l : ℤ) + 1 ≤ 41 := grid_capacity_sensitivity l hz
  exact_mod_cast h41

/-- `Layer: agnostic` (grid/decision layer).

M2 on the grid, all-group parse failure: the empty group imputes to `1/2`, which is the
grid point `n = 10` (`q = 10/20 = 1/2`), and the format-valid reward at that grid point
is at least `1/2` (`halfScale`). This touches the boundary point of the imputation rule
that has no reported value at all. -/
theorem grid_mech_impute_empty_boundary (c : Bool) :
    impute ([] : List ℚ) = 1 / 2 ∧
      halfScale ≤ rewardScale + 40 * cNum c * 10 - 10 ^ 2 := by
  refine ⟨impute_nil, ?_⟩
  cases c <;> decide

/-- `Layer: agnostic` (grid/decision layer).

M2 imputation on the grid: for any two grid points `a/20`, `b/20`, the sum of the scaled
numerators lies in `[0, 40]`, so their mean lies in `[0, 1]`. -/
theorem grid_mech_impute :
    ∀ a b : Fin 21, (0 : ℤ) ≤ (a : ℤ) + b ∧ (a : ℤ) + b ≤ 40 := by
  decide

/-- `Layer: agnostic` (grid/decision layer). `ℚ` form of `grid_mech_impute`: the
imputation of a two-value grid group is their mean and lies in `[0, 1]`. -/
theorem grid_mech_impute_rat (a b : Fin 21) :
    impute [qOfNum (qNum a), qOfNum (qNum b)] = ((a : ℚ) + (b : ℚ)) / 40 ∧
      0 ≤ impute [qOfNum (qNum a), qOfNum (qNum b)] ∧
      impute [qOfNum (qNum a), qOfNum (qNum b)] ≤ 1 := by
  have h := grid_mech_impute a b
  have hp : impute [qOfNum (qNum a), qOfNum (qNum b)] = ((a : ℚ) + (b : ℚ)) / 40 := by
    rw [impute_pair]
    simp only [qOfNum, qNum]
    push_cast
    ring
  have hlo : (0 : ℚ) ≤ (a : ℚ) + (b : ℚ) := by exact_mod_cast h.1
  have hhi : (a : ℚ) + (b : ℚ) ≤ 40 := by exact_mod_cast h.2
  refine ⟨hp, ?_, ?_⟩
  · rw [hp]
    exact div_nonneg (by positivity) (by norm_num)
  · rw [hp]
    linarith

end Frontier.Grid

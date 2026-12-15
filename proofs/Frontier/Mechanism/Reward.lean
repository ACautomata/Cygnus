import Frontier.Layers.Protocol

/-!
# Mechanism-layer reward properties (M1–M3)

`Layer: L2` (protocol/mechanism level).

Every statement in this file is a protocol/mechanism-level fact (协议事实). The format
predicate and the imputation rule are referenced **as protocol facts**: this package does
not formalize the answer-format regular expression, the answer parser, or any
math-verification step. The reward function is `Frontier.rewardOf` from
`Frontier.Layers.Protocol`.

Rows M1–M3 of ticket #61:

* M1 — a format-valid attempt with a binary correctness indicator and confidence in
  `[0, 1]` scores at least `1/2`; a format-invalid attempt scores `0`.
* M2 — after one re-ask, group-mean imputation of the valid reported confidences (with
  `1/2` for a group without a valid value) keeps the format-valid reward at least `1/2`;
  the same solve text in RLCR form without a confidence label scores `0`.
* M3 — the rubric-rlcr capacity domain `ℓ ≤ L` is not reduced by the RLCR label overhead
  `t`, so solve lengths in `(L - t, L]` keep the rubric-rlcr reward at least `1/2` while
  RLCR truncates them to `0`.

The non-implication witnesses (M4) are in `Frontier/Mechanism/NonImplication.lean`.
-/

namespace Frontier.Mechanism

/-! ## M1: format validity and the reward floor -/

/-- `Layer: L2` (protocol fact: 协议事实).

M1: a format-valid attempt whose correctness indicator is `0` or `1` and whose reported
confidence lies in `[0, 1]` scores at least `1/2`. -/
theorem mech_reward_ge_half_of_format_valid (c q : ℚ) (hc : c = 0 ∨ c = 1)
    (h0 : 0 ≤ q) (h1 : q ≤ 1) : 1 / 2 ≤ rewardOf true c q := by
  rw [rewardOf_true]
  rcases hc with rfl | rfl
  · nlinarith
  · nlinarith [sq_nonneg (1 - q)]

/-- `Layer: L2` (protocol fact: 协议事实).

M1: a format-invalid attempt scores `0`, whatever its correctness indicator and reported
confidence are. -/
theorem mech_reward_eq_zero_of_format_invalid (c q : ℚ) : rewardOf false c q = 0 :=
  rewardOf_false c q

/-! ## M2: imputation after one re-ask -/

/-- `Layer: L2` (protocol fact: 协议事实).

Sum of the valid reported confidences of a group, defined by structural recursion. -/
def imputeSum : List ℚ → ℚ
  | [] => 0
  | x :: xs => x + imputeSum xs

/-- `Layer: L2` (protocol fact: 协议事实).

Number of valid reported confidences in a group, defined by structural recursion. -/
def imputeCount : List ℚ → ℕ
  | [] => 0
  | _ :: xs => Nat.succ (imputeCount xs)

/-- `Layer: L2` (protocol fact: 协议事实).

Protocol imputation rule: the mean of the valid reported confidences of the group after
one re-ask; a group without any valid value imputes to `1/2`. The rule is written by
recursion on the list, not as `sum / length`, so the empty group is an explicit `1/2`
rather than a truncated `0`. The provenance of the re-asked values (which attempts are
re-scored) is a protocol fact and is not formalized. -/
def impute (vals : List ℚ) : ℚ :=
  if imputeCount vals = 0 then 1 / 2 else imputeSum vals / (imputeCount vals : ℚ)

/-- `Layer: L2` (protocol fact: 协议事实). The empty group imputes to `1/2`. -/
theorem impute_nil : impute ([] : List ℚ) = 1 / 2 := by
  simp [impute, imputeCount]

/-- `Layer: L2` (protocol fact: 协议事实). A nonempty group imputes to the mean of its
reported values. -/
theorem impute_cons (x : ℚ) (xs : List ℚ) :
    impute (x :: xs) = (x + imputeSum xs) / ((Nat.succ (imputeCount xs) : ℕ) : ℚ) := by
  simp [impute, imputeSum, imputeCount]

/-- `Layer: L2` (protocol fact: 协议事实). The imputation of a two-value group is their
mean. -/
theorem impute_pair (x y : ℚ) : impute [x, y] = (x + y) / 2 := by
  rw [impute_cons]
  simp [imputeSum, imputeCount]

/-- `Layer: L2` (protocol fact: 协议事实).

If every reported value of a group lies in `[0, 1]`, the group sum lies in
`[0, count]`; this is the induction invariant behind `mech_impute_mem_unit`. -/
theorem imputeSum_bounds : ∀ (vals : List ℚ), (∀ v ∈ vals, 0 ≤ v ∧ v ≤ 1) →
    0 ≤ imputeSum vals ∧ imputeSum vals ≤ (imputeCount vals : ℚ)
  | [], _ => by simp [imputeSum, imputeCount]
  | x :: xs, h => by
    have hx : 0 ≤ x ∧ x ≤ 1 := h x (by simp)
    have hxs : ∀ v ∈ xs, 0 ≤ v ∧ v ≤ 1 := fun v hv => h v (by simp [hv])
    have ih := imputeSum_bounds xs hxs
    simp only [imputeSum, imputeCount, Nat.cast_succ]
    exact ⟨by linarith [hx.1, ih.1], by linarith [hx.2, ih.2]⟩

/-- `Layer: L2` (protocol fact: 协议事实).

M2: if every valid reported value of a group lies in `[0, 1]`, then the imputed
confidence lies in `[0, 1]`; the empty group imputes to the midpoint `1/2`. -/
theorem mech_impute_mem_unit (vals : List ℚ) (h : ∀ v ∈ vals, 0 ≤ v ∧ v ≤ 1) :
    0 ≤ impute vals ∧ impute vals ≤ 1 := by
  cases vals with
  | nil => rw [impute_nil]; norm_num
  | cons x xs =>
    rw [impute_cons]
    have hb : 0 ≤ x + imputeSum xs ∧
        x + imputeSum xs ≤ ((Nat.succ (imputeCount xs) : ℕ) : ℚ) := by
      simpa [imputeSum, imputeCount, Nat.cast_succ] using imputeSum_bounds (x :: xs) h
    have hpos : (0 : ℚ) < ((Nat.succ (imputeCount xs) : ℕ) : ℚ) := by
      exact_mod_cast Nat.succ_pos (imputeCount xs)
    refine ⟨div_nonneg hb.1 (le_of_lt hpos), ?_⟩
    exact (div_le_one hpos).mpr hb.2

/-- `Layer: L2` (protocol fact: 协议事实).

M2: a format-valid attempt whose group is imputed from valid values in `[0, 1]` still
scores at least `1/2`. -/
theorem mech_imputed_reward_ge_half (c : ℚ) (hc : c = 0 ∨ c = 1)
    (vals : List ℚ) (h : ∀ v ∈ vals, 0 ≤ v ∧ v ≤ 1) :
    1 / 2 ≤ rewardOf true c (impute vals) := by
  obtain ⟨h0, h1⟩ := mech_impute_mem_unit vals h
  exact mech_reward_ge_half_of_format_valid c (impute vals) hc h0 h1

/-- `Layer: L2` (protocol fact: 协议事实).

Protocol format predicate of the RLCR answer form: an attempt is accepted exactly when
the confidence label is present and parses. The label parser and the regular expression
of the format are referenced as protocol facts, not formalized. -/
def formatValidRLCR (hasConfidenceLabel : Bool) : Bool := hasConfidenceLabel

/-- `Layer: L2` (protocol fact: 协议事实).

M2: the same solve text submitted in RLCR form without a confidence label fails the
format predicate and therefore scores `0`. -/
theorem mech_rlcr_missing_label_reward_zero (c q : ℚ) :
    formatValidRLCR false = false ∧ rewardOf (formatValidRLCR false) c q = 0 := by
  refine ⟨rfl, ?_⟩
  rw [formatValidRLCR, rewardOf_false]

/-! ## M3: capacity domain and label overhead -/

/-- `Layer: agnostic` (protocol fact: 协议事实).

RLCR capacity domain: the solve segment of length `ℓ` plus the confidence-label overhead
`t` must fit the total budget `L`. Written as an `abbrev` so that the capacity test is
decidable in the protocol reward definitions below. -/
abbrev solveFits (L t ℓ : ℕ) : Prop := ℓ + t ≤ L

/-- `Layer: agnostic` (protocol fact: 协议事实).

rubric-rlcr capacity domain: the solve segment is not charged the label overhead, so only
`ℓ ≤ L` is required. -/
abbrev solveFitsRubric (L ℓ : ℕ) : Prop := ℓ ≤ L

/-- `Layer: L2` (protocol fact: 协议事实).

rubric-rlcr reward: the solve segment is checked against `ℓ ≤ L` only; a format-valid
attempt that fits scores the protocol reward, otherwise the attempt is dropped. -/
def rubricReward (L ℓ : ℕ) (c q : ℚ) : ℚ :=
  if solveFitsRubric L ℓ then rewardOf true c q else 0

/-- `Layer: L2` (protocol fact: 协议事实).

RLCR reward: the solve segment plus the label overhead must fit `ℓ + t ≤ L`; an attempt
outside that capacity is truncated and scores `0`. -/
def rlcrReward (L t ℓ : ℕ) (c q : ℚ) : ℚ :=
  if solveFits L t ℓ then rewardOf true c q else 0

/-- `Layer: L2` (protocol fact: 协议事实).

M3: whenever the label overhead `t` is positive and fits the budget, some solve length
lies in `(L - t, L]`, i.e. it clears the rubric-rlcr capacity but not the RLCR capacity. -/
theorem mech_capacity_nonempty (L t : ℕ) (ht : 0 < t) (hL : t ≤ L) :
    ∃ ℓ, ¬ (ℓ + t ≤ L) ∧ ℓ ≤ L := by
  refine ⟨L - t + 1, ?_, ?_⟩ <;> omega

/-- `Layer: L2` (protocol fact: 协议事实).

M3: an RLCR attempt whose solve segment plus label overhead exceeds the budget is
truncated and scores `0`. -/
theorem mech_capacity_rlcr_truncated (L t ℓ : ℕ) (h : ¬ solveFits L t ℓ) (c q : ℚ) :
    rlcrReward L t ℓ c q = 0 := by
  simp [rlcrReward, h]

/-- `Layer: L2` (protocol fact: 协议事实).

M3: in the rubric-rlcr capacity regime `ℓ ≤ L`, a format-valid attempt scores at least
`1/2` regardless of the solve length. -/
theorem mech_capacity_rubric_ge_half (L ℓ : ℕ) (h : solveFitsRubric L ℓ)
    (c q : ℚ) (hc : c = 0 ∨ c = 1) (h0 : 0 ≤ q) (h1 : q ≤ 1) :
    1 / 2 ≤ rubricReward L ℓ c q := by
  have hr : rubricReward L ℓ c q = rewardOf true c q := by simp [rubricReward, h]
  rw [hr]
  exact mech_reward_ge_half_of_format_valid c q hc h0 h1

/-- `Layer: L2` (protocol fact: 协议事实).

M3: for the same budget `L`, a positive label overhead `t` and any solve length in
`(L - t, L]`, the rubric-rlcr reward is at least `1/2` while the RLCR reward is `0`. -/
theorem mech_capacity_gap (L t ℓ : ℕ) (hr : solveFitsRubric L ℓ)
    (hn : ¬ solveFits L t ℓ) (c q : ℚ) (hc : c = 0 ∨ c = 1) (h0 : 0 ≤ q) (h1 : q ≤ 1) :
    1 / 2 ≤ rubricReward L ℓ c q ∧ rlcrReward L t ℓ c q = 0 :=
  ⟨mech_capacity_rubric_ge_half L ℓ hr c q hc h0 h1,
   mech_capacity_rlcr_truncated L t ℓ hn c q⟩

/-- `Layer: agnostic` (protocol fact: 协议事实).

M3 sensitivity: if RLCR is granted the larger budget `L + t`, no solve length that fits
the rubric-rlcr capacity is still truncated, so the discrepancy domain is empty. -/
theorem mech_capacity_sensitivity (L t ℓ : ℕ) :
    ¬ (solveFitsRubric L ℓ ∧ ¬ solveFits (L + t) t ℓ) := by
  rintro ⟨h1, h2⟩
  have h1' : ℓ ≤ L := h1
  exact h2 (by omega)

end Frontier.Mechanism

/-
Verification of the reward arithmetic and importance-sampling facts used by Cygnus.
Natural-language proofs and reproduction steps are in `reward-arithmetic.md`, next to this file.
-/
import Mathlib

open Finset BigOperators

noncomputable section

/-! ## Part 1: the reward `R c q = c - (q - c)^2` with outcome `c ∈ {0, 1}` -/

def R (c q : ℝ) : ℝ := c - (q - c) ^ 2

theorem R_binary {c : ℝ} (hc : c = 0 ∨ c = 1) (q : ℝ) : R c q = 2 * q * c - q ^ 2 := by
  simp only [R]; rcases hc with h | h <;> subst h <;> ring

theorem R_gap (q : ℝ) : R 1 q - R 0 q = 2 * q := by
  rw [R_binary (Or.inr rfl), R_binary (Or.inl rfl)]; ring

theorem R_extremes : R 1 1 = 1 ∧ R 0 1 = -1 ∧ R 1 0 = 0 ∧ R 0 0 = 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp [R]

theorem R_wrong_nonpos {q : ℝ} : R 0 q ≤ 0 := by
  rw [R_binary (Or.inl rfl)]; nlinarith [sq_nonneg q]

theorem R_correct_nonneg {q : ℝ} (h0 : 0 ≤ q) (h1 : q ≤ 1) : 0 ≤ R 1 q := by
  rw [R_binary (Or.inr rfl)]
  nlinarith [mul_nonneg h0 (sub_nonneg.mpr h1)]

theorem R_correct_mono {q₁ q₂ : ℝ} (_h1 : 0 ≤ q₁) (h2 : q₁ ≤ q₂) (h3 : q₂ ≤ 1) :
    R 1 q₁ ≤ R 1 q₂ := by
  have key : R 1 q₂ - R 1 q₁ = (q₂ - q₁) * (2 - q₁ - q₂) := by
    rw [R_binary (Or.inr rfl), R_binary (Or.inr rfl)]; ring
  have hn : 0 ≤ (q₂ - q₁) * (2 - q₁ - q₂) :=
    mul_nonneg (sub_nonneg.mpr h2) (by linarith)
  linarith

theorem R_wrong_mono {q₁ q₂ : ℝ} (h1 : 0 ≤ q₁) (h2 : q₁ ≤ q₂) : R 0 q₂ ≤ R 0 q₁ := by
  have key : R 0 q₁ - R 0 q₂ = (q₂ - q₁) * (q₁ + q₂) := by
    rw [R_binary (Or.inl rfl), R_binary (Or.inl rfl)]; ring
  have hn : 0 ≤ (q₂ - q₁) * (q₁ + q₂) :=
    mul_nonneg (sub_nonneg.mpr h2) (add_nonneg h1 (le_trans h1 h2))
  linarith

/-! ## Part 2: expected reward -/

/-- Expected reward when the rollout is correct with probability `p` and the confidence is `q`. -/
def ExpR (p q : ℝ) : ℝ := p * R 1 q + (1 - p) * R 0 q

theorem ExpR_eq (p q : ℝ) : ExpR p q = p ^ 2 - (q - p) ^ 2 := by
  rw [ExpR, R_binary (Or.inr rfl), R_binary (Or.inl rfl)]; ring

theorem ExpR_le (p q : ℝ) : ExpR p q ≤ p ^ 2 := by
  rw [ExpR_eq]; linarith [sq_nonneg (q - p)]

theorem ExpR_eq_iff (p q : ℝ) : ExpR p q = p ^ 2 ↔ q = p := by
  rw [ExpR_eq]
  constructor
  · intro h
    have h2 : (q - p) ^ 2 = 0 := by linarith
    have := sq_eq_zero_iff.mp h2
    linarith
  · rintro rfl; simp

theorem sq_le_self {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) : p ^ 2 ≤ p := by
  nlinarith

/-- Gain in expected reward from raising accuracy `p₁` to `p₂` when the confidence is calibrated. -/
theorem ExpR_gain {p₁ p₂ : ℝ} : ExpR p₂ p₂ - ExpR p₁ p₁ = (p₂ - p₁) * (p₁ + p₂) := by
  rw [ExpR_eq, ExpR_eq]; simp; ring

/-! ## Part 3: a group in which every rollout gets the same confidence `q` -/

theorem const_q_centered {n : ℕ} (hn : n ≠ 0) (c : Fin n → ℝ)
    (hc : ∀ i, c i = 0 ∨ c i = 1) (q : ℝ) (i : Fin n) :
    R (c i) q - (∑ j, R (c j) q) / n = 2 * q * (c i - (∑ j, c j) / n) := by
  have hR : ∀ j, R (c j) q = 2 * q * c j - q ^ 2 := fun j => R_binary (hc j) q
  simp only [hR, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin]
  field_simp
  ring

/-! ## Part 4: importance sampling on a finite space -/

variable {α : Type*} [Fintype α] {F : Type*} [Field F]

/-- Importance-sampling identity: reweighting a behaviour sample by `t / b` recovers the target
expectation, provided the target puts no mass where the behaviour puts none. -/
theorem is_identity (b t f : α → F) (h : ∀ x, b x = 0 → t x = 0) :
    ∑ x, (t x / b x) * f x * b x = ∑ x, t x * f x := by
  refine Finset.sum_congr rfl fun x _ => ?_
  by_cases hb : b x = 0
  · rw [h x hb, hb]; simp
  · field_simp [hb]

def b2 : Fin 2 → ℝ := fun _ => 1 / 2
def t2 : Fin 2 → ℝ := fun x => if x = 0 then 3 / 4 else 1 / 4

theorem trunc_bound (ρ C : ℝ) : min ρ C ≤ C := by simp

/-- Truncation bounds the weight but breaks the identity: two-point counterexample.
Behaviour `(1/2, 1/2)`, target `(3/4, 1/4)`, threshold `1`, `f = 1`:
the truncated estimator has expectation `3/4`, the true expectation is `1`. -/
theorem truncation_bias :
    (∑ x : Fin 2, min (t2 x / b2 x) 1 * b2 x) = 3 / 4 ∧ (∑ x : Fin 2, t2 x * 1) = 1 := by
  constructor <;> rw [Fin.sum_univ_two] <;> norm_num [b2, t2, min_def]

/-! ## Part 5: the reward as implemented in the paper's code (`reward_fns.py`, weights 0.5/0.5/0.5) -/

/-- RLCR configuration: `0.5 f + 0.5 c + 0.5 (1 - (c - q)^2)`. -/
def Rcode (f c q : ℝ) : ℝ := (1 / 2) * f + (1 / 2) * c + (1 / 2) * (1 - (c - q) ^ 2)

/-- RLVR configuration: `0.5 f + 0.5 c`. -/
def Rl (f c : ℝ) : ℝ := (1 / 2) * f + (1 / 2) * c

/-- When the format is valid, the implemented reward is an affine image of the paper's Eq. 8. -/
theorem Rcode_affine {c : ℝ} (hc : c = 0 ∨ c = 1) (q : ℝ) : Rcode 1 c q = 1 + (1 / 2) * R c q := by
  simp only [Rcode, R]; rcases hc with h | h <;> subst h <;> ring

theorem Rcode_gap (q : ℝ) : Rcode 1 1 q - Rcode 1 0 q = q := by
  simp only [Rcode]; ring

theorem Rl_gap : Rl 1 1 - Rl 1 0 = 1 / 2 := by
  simp only [Rl]; ring

/-- Relative to the correctness-only reward, the correct/wrong gap is scaled by `2 q`. -/
theorem Rcode_gap_ratio (q : ℝ) : Rcode 1 1 q - Rcode 1 0 q = 2 * q * (Rl 1 1 - Rl 1 0) := by
  simp only [Rcode, Rl]; ring

theorem Rcode_extremes :
    Rcode 1 1 1 = 3 / 2 ∧ Rcode 1 0 1 = 1 / 2 ∧ Rcode 1 1 0 = 1 ∧ Rcode 1 0 0 = 1 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp [Rcode] <;> ring

/-- The smallest reward of a valid-format rollout is `1/2`, so a format failure (reward 0) is worse. -/
theorem Rcode_valid_lower {c q : ℝ} (hc : c = 0 ∨ c = 1) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    1 / 2 ≤ Rcode 1 c q := by
  rw [Rcode_affine hc q]
  rcases hc with h | h
  · subst h; rw [R_binary (Or.inl rfl)]; nlinarith [sq_le_self hq0 hq1]
  · subst h; rw [R_binary (Or.inr rfl)]; nlinarith

theorem Rcode_correct_mono {q₁ q₂ : ℝ} (h1 : 0 ≤ q₁) (h2 : q₁ ≤ q₂) (h3 : q₂ ≤ 1) :
    Rcode 1 1 q₁ ≤ Rcode 1 1 q₂ := by
  rw [Rcode_affine (Or.inr rfl), Rcode_affine (Or.inr rfl)]
  have := R_correct_mono h1 h2 h3
  linarith

theorem Rcode_wrong_mono {q₁ q₂ : ℝ} (h1 : 0 ≤ q₁) (h2 : q₁ ≤ q₂) : Rcode 1 0 q₂ ≤ Rcode 1 0 q₁ := by
  rw [Rcode_affine (Or.inl rfl), Rcode_affine (Or.inl rfl)]
  have := R_wrong_mono h1 h2
  linarith

theorem sum_affine_div {n : ℕ} (hn : n ≠ 0) (g : Fin n → ℝ) (a b : ℝ) :
    (∑ j, (a + b * g j)) / n = a + b * (∑ j, g j) / n := by
  simp only [Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  field_simp
  ring

/-- Constant confidence `q` inside a group: the centred implemented reward is `q` times the centred outcome,
which is `2 q` times the centred correctness-only reward. -/
theorem const_q_centered_code {n : ℕ} (hn : n ≠ 0) (c : Fin n → ℝ)
    (hc : ∀ i, c i = 0 ∨ c i = 1) (q : ℝ) (i : Fin n) :
    Rcode 1 (c i) q - (∑ j, Rcode 1 (c j) q) / n = q * (c i - (∑ j, c j) / n) := by
  have key : ∀ j, Rcode 1 (c j) q = 1 + (1 / 2) * R (c j) q := fun j => Rcode_affine (hc j) q
  have hs : (∑ j, Rcode 1 (c j) q) / n = 1 + (1 / 2) * (∑ j, R (c j) q) / n := by
    simp only [key]
    exact sum_affine_div hn (fun j => R (c j) q) 1 (1 / 2)
  rw [key i, hs]
  have h2 : (1 / 2 * ∑ j, R (c j) q) / n = (1 / 2) * ((∑ j, R (c j) q) / n) := by ring
  rw [h2]
  have h := const_q_centered hn c hc q i
  linarith

/-! ## Part 6: which scorer version the importance-sampling estimator targets -/

variable {S C : Type*} [Fintype S] [Fintype C]

/-- Mean reward of the confidence that scorer `g` gives to the solve segment `s`. -/
def expConf (g : S → C → ℝ) (r : S → C → ℝ) (s : S) : ℝ := ∑ c, g s c * r s c

/-- Objective with solve segments from `t` and confidence from scorer `h`. -/
def obj (t : S → ℝ) (h : S → C → ℝ) (r : S → C → ℝ) : ℝ := ∑ s, t s * expConf h r s

/-- Importance-sampling estimator over solve segments. The confidence of `s` comes from scorer `g`. -/
def isEst (b t : S → ℝ) (g : S → C → ℝ) (r : S → C → ℝ) : ℝ :=
  ∑ s, (t s / b s) * expConf g r s * b s

/-- The ratio on the solve segment corrects the behaviour policy. It leaves the scorer at the
version that produced the confidence. -/
theorem isEst_eq_obj (b t : S → ℝ) (g : S → C → ℝ) (r : S → C → ℝ) (hsup : ∀ s, b s = 0 → t s = 0) :
    isEst b t g r = obj t g r := by
  rw [isEst, obj]
  exact is_identity b t (fun s => expConf g r s) hsup

/-- If the confidence is drawn from the target scorer, the estimator is exact for the target
objective. -/
theorem isEst_eq_obj_self (b t : S → ℝ) (h : S → C → ℝ) (r : S → C → ℝ)
    (hsup : ∀ s, b s = 0 → t s = 0) : isEst b t h r = obj t h r :=
  isEst_eq_obj b t h r hsup

/-! Two solve segments; the target policy keeps only the second one. The reward of a solve segment
is its index. One confidence value, so the scorer has no choice. -/

def bS : Fin 2 → ℝ := fun _ => 1 / 2
def tS : Fin 2 → ℝ := fun x => if x = 1 then 1 else 0
def rS : Fin 2 → Fin 1 → ℝ := fun s _ => (s : ℝ)
def gS : Fin 2 → Fin 1 → ℝ := fun _ _ => 1

/-- A fresh scorer on stale rollouts still needs the ratio. Without the ratio the stale rollout
contributes: the estimate is `1/2` instead of `1`. -/
theorem fresh_scorer_needs_ratio :
    (∑ s : Fin 2, bS s * expConf gS rS s) = 1 / 2 ∧ isEst bS tS gS rS = 1 := by
  have hsup : ∀ s : Fin 2, bS s = 0 → tS s = 0 := fun s h => absurd h (by simp [bS])
  constructor
  · rw [Fin.sum_univ_two]
    simp [expConf, gS, rS, bS]
  · rw [isEst_eq_obj bS tS gS rS hsup, obj]
    simp [expConf, gS, rS, tS]

/-! One solve segment, on policy. Two confidence values, 0 and 1. The reward is the confidence. -/

def g0 : Fin 1 → Fin 2 → ℝ := fun _ c => if c = 0 then 1 else 0
def h1 : Fin 1 → Fin 2 → ℝ := fun _ c => if c = 1 then 1 else 0
def rC : Fin 1 → Fin 2 → ℝ := fun _ c => (c : ℝ)

/-- A recorded confidence keeps the old scorer's objective. The solve segment is on policy here, so
the ratio is 1 and cannot see the scorer's version: the estimate is `0`, the target objective is
`1`. -/
theorem recorded_conf_keeps_old_scorer :
    isEst (fun _ => 1) (fun _ => 1) g0 rC = 0 ∧ obj (fun _ => 1) h1 rC = 1 := by
  constructor
  · simp [isEst, expConf, g0, rC]
  · simp [obj, expConf, h1, rC]

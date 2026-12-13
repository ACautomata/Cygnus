import Mathlib

/-!
# Finite probability layer

`Layer: agnostic.`

Probability is modeled by finitely supported weights valued in `ℚ` on a finite type `Ω`.
Rational weights keep the layer decidable-friendly for the grid layer, without introducing
measure theory. All statements in this file are layer-agnostic: they say nothing about
which conditioning variable (L1 question, L2 solve segment, L3 group) is in use.

The variance decomposition `var_decomp` of design section A is deliberately *not* stated
here; it is the subject of ticket #59 (E3), which layers it on top of `var_eq`.
-/

open scoped BigOperators

namespace Frontier

/-- A finitely supported probability mass function on `Ω`, with rational weights.
Total mass is exactly one; the empty-space case is ruled out by `total`. -/
structure FinProb (Ω : Type) [Fintype Ω] where
  /-- Weight of each outcome. -/
  w : Ω → ℚ
  /-- Weights are nonnegative. -/
  nonneg : ∀ ω, 0 ≤ w ω
  /-- Weights sum to one. -/
  total : (∑ ω, w ω) = 1

namespace FinProb

variable {Ω : Type} [Fintype Ω]

/-- `Layer: agnostic`.

Expectation of a rational-valued observable. -/
def E (P : FinProb Ω) (X : Ω → ℚ) : ℚ := ∑ ω, P.w ω * X ω

/-- `Layer: agnostic`.

Expectation is additive. -/
theorem E_add (P : FinProb Ω) (X Y : Ω → ℚ) :
    P.E (fun ω => X ω + Y ω) = P.E X + P.E Y := by
  simp only [E, mul_add, Finset.sum_add_distrib]

/-- `Layer: agnostic`.

Expectation is subtractive. -/
theorem E_sub (P : FinProb Ω) (X Y : Ω → ℚ) :
    P.E (fun ω => X ω - Y ω) = P.E X - P.E Y := by
  simp only [E, mul_sub, Finset.sum_sub_distrib]

/-- `Layer: agnostic`.

Expectation commutes with left scalar multiplication. -/
theorem E_mul_left (P : FinProb Ω) (a : ℚ) (X : Ω → ℚ) :
    P.E (fun ω => a * X ω) = a * P.E X := by
  simp only [E]
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun ω _ => by ring)

/-- `Layer: agnostic`.

Expectation of a constant observable. -/
theorem E_const (P : FinProb Ω) (a : ℚ) : P.E (fun _ => a) = a := by
  simp only [E, ← Finset.sum_mul, P.total, one_mul]

/-- `Layer: agnostic`.

Expectation only sees the observable pointwise. -/
theorem E_congr (P : FinProb Ω) {X Y : Ω → ℚ} (h : ∀ ω, X ω = Y ω) : P.E X = P.E Y := by
  simp only [E]
  exact Finset.sum_congr rfl (fun ω _ => by rw [h ω])

/-- `Layer: agnostic`.

Expectation of a sum of three observables. -/
theorem E_add3 (P : FinProb Ω) (X Y Z : Ω → ℚ) :
    P.E (fun ω => X ω + Y ω + Z ω) = P.E X + P.E Y + P.E Z := by
  rw [E_add P (fun ω => X ω + Y ω) Z, E_add P X Y]

/-- Variance of a rational-valued observable. -/
def Var (P : FinProb Ω) (X : Ω → ℚ) : ℚ := P.E (fun ω => (X ω - P.E X) ^ 2)

/-- `Layer: agnostic`.

Computational form of the variance: second moment minus squared mean. -/
theorem var_eq (P : FinProb Ω) (X : Ω → ℚ) :
    P.Var X = P.E (fun ω => X ω ^ 2) - (P.E X) ^ 2 := by
  have h : (fun ω => (X ω - P.E X) ^ 2)
      = fun ω => X ω ^ 2 + (-(2 * P.E X)) * X ω + (P.E X) ^ 2 := by
    funext ω
    ring
  unfold Var
  rw [h, E_add3, E_mul_left, E_const]
  ring

variable {κ : Type} [Fintype κ] [DecidableEq κ]

/-- Probability mass of the event `Y = y`. -/
def mass (P : FinProb Ω) (Y : Ω → κ) (y : κ) : ℚ :=
  ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω

/-- Weighted sum of `X` over the slice `Y = y` (unnormalized conditional mean). -/
def sliceSum (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ) (y : κ) : ℚ :=
  ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * X ω

/-- `Layer: L2` (this definition *is* the L2-layer symbol of the package).

L2 determinacy: the observable `X` is a function of the conditioning variable `Y`.
A theorem that takes `IsDetGiven P Y X` as a hypothesis is an L2 statement: it says
that inside every `Y`-slice the confidence channel is a constant. -/
def IsDetGiven (_P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ) : Prop :=
  ∀ ω ω', Y ω = Y ω' → X ω = X ω'

/-- Conditional mean given `Y`, specified by its defining equation rather than by division;
zero-mass slices never enter any conclusion. -/
structure CondMean (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ) where
  /-- The slice means. -/
  c : κ → ℚ
  /-- Defining equation `mass y * c y = sliceSum y` for every slice. -/
  spec : ∀ y, P.mass Y y * c y = P.sliceSum Y X y

/-- Variance of `X` within the slice `Y = y`, measured around the conditional mean. -/
def sliceVar (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ) (m : CondMean P Y X) (y : κ) : ℚ :=
  ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * (X ω - m.c y) ^ 2

end FinProb

end Frontier

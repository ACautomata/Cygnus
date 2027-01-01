import Mathlib

open scoped BigOperators

/-! # Protocol-level reward, shared finite-probability types: `rewardOf` and `FinProb`.
Does not formalize the answer parser, the format regex, or training dynamics. -/

namespace Frontier

structure FinProb (Ω : Type) [Fintype Ω] where
  w : Ω → ℚ
  nonneg : ∀ ω, 0 ≤ w ω
  total : (∑ ω, w ω) = 1

namespace FinProb

variable {Ω : Type} [Fintype Ω]

def E (P : FinProb Ω) (X : Ω → ℚ) : ℚ := ∑ ω, P.w ω * X ω

def Var (P : FinProb Ω) (X : Ω → ℚ) : ℚ := P.E (fun ω => (X ω - P.E X) ^ 2)

variable {κ : Type} [Fintype κ] [DecidableEq κ]

def mass (P : FinProb Ω) (Y : Ω → κ) (y : κ) : ℚ :=
  ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω

def sliceSum (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ) (y : κ) : ℚ :=
  ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * X ω

structure CondMean (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ) where
  c : κ → ℚ
  spec : ∀ y, P.mass Y y * c y = P.sliceSum Y X y

def sliceVar (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ) (m : CondMean P Y X) (y : κ) : ℚ :=
  ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * (X ω - m.c y) ^ 2

end FinProb

abbrev GroupIndex (K : ℕ) := Fin K
/-- Protocol reward of one attempt: `1/2 + c/2 + (1 - (c - q)^2)/2` if format-valid, else `0`. -/
def rewardOf (formatValid : Bool) (c q : ℚ) : ℚ :=
  if formatValid then 1 / 2 + c / 2 + (1 - (c - q) ^ 2) / 2 else 0
/-- A format-valid attempt scores the Brier-shaped protocol reward. -/
@[simp] theorem rewardOf_true (c q : ℚ) :
    rewardOf true c q = 1 / 2 + c / 2 + (1 - (c - q) ^ 2) / 2 := rfl
/-- A format-invalid attempt scores `0`. -/
@[simp] theorem rewardOf_false (c q : ℚ) : rewardOf false c q = 0 := rfl

end Frontier

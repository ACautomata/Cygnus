import Frontier.Layers.Prob

/-!
# E3: two-layer variance decomposition

`Layer: L2` (outer layer of the conditioning discipline).

This file lands the conditional-layer discipline of spec #57 section E3 as types and
theorems on top of the finite probability layer `Frontier.Layers.Prob`.

* `Y` is the **solve segment** (the solve text without the confidence label); `X` is the
  confidence channel. For the deterministic arm `Ĝ_U` (greedy scoring) `X` is a function
  of `Y`; for the label arm `Ĝ_R` (training-temperature label sampling) `X` still varies
  inside each `Y`-slice.
* `est_total_variance` is the total-variance decomposition
  `Var X = ∑_y Var(X | Y = y) + Var(E[X | Y])`, with the conditional law encoded by
  `CondMean` (a defining equation, no division; zero-mass slices never enter a conclusion).
* `est_cond_var_zero_of_det` is the L2 determinacy statement; `est_two_point_var_pos` and
  `est_label_arm_cond_var_pos` give the positive conditional variance of a two-label slice.
* The two witnesses `est_total_var_order_witness` and
  `est_total_var_reverse_order_witness` show that the strict order of conditional
  variances does **not** fix the sign of the difference of total variances.

No theorem of this file uses the L1 per-question accuracy `p`; the L2 statements below do
not appear next to any L1 quantity.
-/

open scoped BigOperators

namespace Frontier

variable {Ω κ : Type} [Fintype Ω] [Fintype κ] [DecidableEq κ]

/-- `Layer: agnostic`.

Computational form of the variance (thin wrapper around `FinProb.var_eq`): the variance
is the second moment minus the squared mean. -/
theorem est_var_eq (P : FinProb Ω) (X : Ω → ℚ) :
    P.Var X = P.E (fun ω => X ω ^ 2) - (P.E X) ^ 2 :=
  FinProb.var_eq P X

/-- `Layer: L2`.

The conditional mean has the same expectation as `X` itself:
`E[m(Y)] = E[X]`. Proof: sum `mass y * c y = sliceSum y` over the slices and reassemble
the fibers. -/
theorem est_E_condMean_eq (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ)
    (m : FinProb.CondMean P Y X) :
    P.E (fun ω => m.c (Y ω)) = P.E X := by
  classical
  simp only [FinProb.E]
  rw [← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
    (fun ω => P.w ω * m.c (Y ω))]
  rw [← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
    (fun ω => P.w ω * X ω)]
  refine Finset.sum_congr rfl (fun y _ => ?_)
  have h1 : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * m.c (Y ω))
      = P.mass Y y * m.c y := by
    rw [FinProb.mass]
    calc (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * m.c (Y ω))
        = ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * m.c y :=
          Finset.sum_congr rfl (fun ω hω => by rw [(Finset.mem_filter.mp hω).2])
      _ = (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω) * m.c y := by
          rw [Finset.sum_mul]
  have h2 : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * X ω)
      = P.sliceSum Y X y := rfl
  rw [h1, h2, m.spec y]

omit [Fintype κ] in
/-- `Layer: L2`.

The squared deviation inside a slice: `∑_{Y=y} w (X - m(y)) = sliceSum y - mass y * m(y)`,
which vanishes by `CondMean.spec`. -/
theorem est_slice_deviation_eq (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ)
    (m : FinProb.CondMean P Y X) (y : κ) :
    (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * (X ω - m.c y))
      = P.sliceSum Y X y - P.mass Y y * m.c y := by
  classical
  have hpt : ∀ ω, P.w ω * (X ω - m.c y) = P.w ω * X ω - P.w ω * m.c y :=
    fun ω => by ring
  simp only [hpt]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul]
  rfl

/-- `Layer: L2`.

The covariance between `X` and the conditional mean vanishes inside the decomposition:
`E[(X - m(Y)) * (m(Y) - E X)] = 0`. This is the term killed by `CondMean.spec`. -/
theorem est_E_cross_eq_zero (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ)
    (m : FinProb.CondMean P Y X) :
    P.E (fun ω => (X ω - m.c (Y ω)) * (m.c (Y ω) - P.E X)) = 0 := by
  classical
  rw [FinProb.E]
  rw [← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
    (fun ω => P.w ω * ((X ω - m.c (Y ω)) * (m.c (Y ω) - P.E X)))]
  refine Finset.sum_eq_zero (fun y _ => ?_)
  have hinner : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
        P.w ω * ((X ω - m.c (Y ω)) * (m.c (Y ω) - P.E X)))
      = (m.c y - P.E X) * (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
          P.w ω * (X ω - m.c y)) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun ω hω => by
      rw [(Finset.mem_filter.mp hω).2]; ring)
  rw [hinner, est_slice_deviation_eq, m.spec y, sub_self, mul_zero]

/-- `Layer: L2`.

Square expansion around the conditional mean:
`E[(X - E X)^2] = E[(X - m(Y))^2] + E[(m(Y) - E X)^2]`. -/
theorem est_second_moment_decomp (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ)
    (m : FinProb.CondMean P Y X) :
    P.E (fun ω => (X ω - P.E X) ^ 2)
      = P.E (fun ω => (X ω - m.c (Y ω)) ^ 2)
        + P.E (fun ω => (m.c (Y ω) - P.E X) ^ 2) := by
  have hpt : ∀ ω, (X ω - P.E X) ^ 2
      = (X ω - m.c (Y ω)) ^ 2
        + 2 * ((X ω - m.c (Y ω)) * (m.c (Y ω) - P.E X))
        + (m.c (Y ω) - P.E X) ^ 2 := fun ω => by ring
  simp only [hpt]
  rw [FinProb.E_add3, FinProb.E_mul_left, est_E_cross_eq_zero]
  ring

/-- `Layer: L2`.

Fiberwise reassembly of the within-slice squared deviations:
`E[(X - m(Y))^2] = ∑_y sliceVar(y)`. -/
theorem est_E_cond_sq_eq_sum_sliceVar (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ)
    (m : FinProb.CondMean P Y X) :
    P.E (fun ω => (X ω - m.c (Y ω)) ^ 2) = ∑ y, P.sliceVar Y X m y := by
  classical
  rw [FinProb.E]
  rw [← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
    (fun ω => P.w ω * (X ω - m.c (Y ω)) ^ 2)]
  refine Finset.sum_congr rfl (fun y _ => ?_)
  rw [FinProb.sliceVar]
  exact Finset.sum_congr rfl (fun ω hω => by rw [(Finset.mem_filter.mp hω).2])

/-- `Layer: L2`.

The conditional mean is centered like `X`: `Var(m(Y)) = E[(m(Y) - E X)^2]`. -/
theorem est_Var_condMean_eq (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ)
    (m : FinProb.CondMean P Y X) :
    P.Var (fun ω => m.c (Y ω)) = P.E (fun ω => (m.c (Y ω) - P.E X) ^ 2) := by
  rw [FinProb.Var, est_E_condMean_eq P Y X m]

/-- `Layer: L2` (outer layer).

Total-variance decomposition over the solve segment `Y`:
`Var X = ∑_y Var(X | Y = y) + Var(E[X | Y])`, where the within-slice variances are
unnormalized (`sliceVar` multiplies by the slice mass) and the conditional mean is given
by `CondMean`. -/
theorem est_total_variance (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ)
    (m : FinProb.CondMean P Y X) :
    P.Var X = (∑ y, P.sliceVar Y X m y) + P.Var (fun ω => m.c (Y ω)) := by
  calc P.Var X = P.E (fun ω => (X ω - P.E X) ^ 2) := rfl
    _ = P.E (fun ω => (X ω - m.c (Y ω)) ^ 2)
          + P.E (fun ω => (m.c (Y ω) - P.E X) ^ 2) :=
        est_second_moment_decomp P Y X m
    _ = (∑ y, P.sliceVar Y X m y)
          + P.E (fun ω => (m.c (Y ω) - P.E X) ^ 2) := by
        rw [est_E_cond_sq_eq_sum_sliceVar P Y X m]
    _ = (∑ y, P.sliceVar Y X m y) + P.Var (fun ω => m.c (Y ω)) := by
        rw [est_Var_condMean_eq P Y X m]

omit [Fintype κ] in
/-- `Layer: L2`.

L2 determinacy: if `X` is a function of `Y` (the greedy-scoring arm `Ĝ_U`), then every
within-slice variance vanishes. Zero-mass slices are handled by the absence of terms,
not by division. -/
theorem est_cond_var_zero_of_det (P : FinProb Ω) (Y : Ω → κ) (X : Ω → ℚ)
    (m : FinProb.CondMean P Y X) (hdet : P.IsDetGiven Y X) :
    ∀ y, P.sliceVar Y X m y = 0 := by
  classical
  intro y
  by_cases hne : (Finset.univ.filter (fun ω => Y ω = y)).Nonempty
  · obtain ⟨ω₀, hω₀⟩ := hne
    have hY₀ : Y ω₀ = y := (Finset.mem_filter.mp hω₀).2
    have hX : ∀ ω ∈ Finset.univ.filter (fun ω => Y ω = y), X ω = X ω₀ :=
      fun ω hω => hdet ω ω₀ (by rw [(Finset.mem_filter.mp hω).2, hY₀])
    have hsum : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
          P.w ω * (X ω - m.c y) ^ 2)
        = (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω)
            * (X ω₀ - m.c y) ^ 2 := by
      calc (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
            P.w ω * (X ω - m.c y) ^ 2)
          = ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
              P.w ω * (X ω₀ - m.c y) ^ 2 :=
            Finset.sum_congr rfl (fun ω hω => by rw [hX ω hω])
        _ = (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω)
              * (X ω₀ - m.c y) ^ 2 := by rw [Finset.sum_mul]
    rw [FinProb.sliceVar, hsum]
    have hspec := m.spec y
    have hmass : P.mass Y y = ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω := rfl
    have hsliceSum : P.sliceSum Y X y
        = ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * X ω := rfl
    have hsumX : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * X ω)
        = (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω) * X ω₀ := by
      calc (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * X ω)
          = ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * X ω₀ :=
            Finset.sum_congr rfl (fun ω hω => by rw [hX ω hω])
        _ = (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω) * X ω₀ := by
            rw [Finset.sum_mul]
    have hmul : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω)
        * (X ω₀ - m.c y) = 0 := by
      have hkey : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω) * m.c y
          = (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω) * X ω₀ := by
        rw [← hmass, hspec, hsliceSum, hsumX, ← hmass]
      rw [mul_sub, hkey, sub_self]
    calc (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω) * (X ω₀ - m.c y) ^ 2
        = ((∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω)
            * (X ω₀ - m.c y)) * (X ω₀ - m.c y) := by ring
      _ = 0 := by rw [hmul]; ring
  · rw [FinProb.sliceVar]
    have hempty : Finset.univ.filter (fun ω => Y ω = y) = ∅ :=
      Finset.not_nonempty_iff_eq_empty.mp hne
    rw [hempty]
    simp

/-- `Layer: agnostic` (scalar algebra).

Variance of a two-point distribution with masses `wa`, `wb > 0` summing to one and distinct
atoms `a ≠ b` is strictly positive. This is the scalar core of the two-label slice
instantiation below. -/
theorem est_two_point_var_pos (a b wa wb : ℚ) (hab : a ≠ b)
    (hwa : 0 < wa) (hwb : 0 < wb) (hw : wa + wb = 1) :
    0 < wa * (a - (wa * a + wb * b)) ^ 2 + wb * (b - (wa * a + wb * b)) ^ 2 := by
  have hwa' : wa = 1 - wb := by linarith
  have hwb' : wb = 1 - wa := by linarith
  have h1 : a - (wa * a + wb * b) = wb * (a - b) := by rw [hwa']; ring
  have h2 : b - (wa * a + wb * b) = -wa * (a - b) := by rw [hwb']; ring
  rw [h1, h2]
  have hsq : 0 < (a - b) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hab)
  have hcalc : wa * (wb * (a - b)) ^ 2 + wb * (-wa * (a - b)) ^ 2
      = (wa * wb) * (a - b) ^ 2 * (wa + wb) := by ring
  rw [hcalc, hw, mul_one]
  exact mul_pos (mul_pos hwa hwb) hsq

/-- `Layer: L2`.

Two-label slice instantiation: on the uniform space `Fin 2 × Fin 2`, `Y` is the solve
segment (first coordinate, excluding the confidence label) and `X` is the rubric
confidence of a label draw, taking the two distinct values `a ≠ b` with equal branch mass
`1/4` inside each segment of mass `1/2`. The within-slice variance is `(a - b)^2 / 8 > 0`:
conditioned on the solve segment `Ĝ_R` is still random, while `Ĝ_U` would be a function of
`Y` by `est_cond_var_zero_of_det`. -/
theorem est_label_arm_cond_var_pos (a b : ℚ) (hab : a ≠ b) :
    ∃ (P : FinProb (Fin 2 × Fin 2)) (X : Fin 2 × Fin 2 → ℚ)
      (m : FinProb.CondMean P Prod.fst X),
      P.mass Prod.fst 0 = 1 / 2 ∧ (0 : ℚ) < P.mass Prod.fst 0 ∧
      P.w (0, 0) = 1 / 4 ∧ P.w (0, 1) = 1 / 4 ∧
      P.sliceVar Prod.fst X m 0 = (a - b) ^ 2 / 8 ∧
      0 < P.sliceVar Prod.fst X m 0 := by
  classical
  let P : FinProb (Fin 2 × Fin 2) :=
    { w := fun _ => 1 / 4
      nonneg := by intro _; norm_num
      total := by
        rw [Fintype.sum_prod_type]
        simp
        norm_num }
  let X : Fin 2 × Fin 2 → ℚ := fun ω => if ω.2 = 0 then a else b
  have hmass0 : P.mass Prod.fst 0 = 1 / 2 := by
    rw [FinProb.mass, Finset.sum_filter, Fintype.sum_prod_type_right]
    simp [Finset.sum_ite_eq', P]
    norm_num
  let m : FinProb.CondMean P Prod.fst X :=
    { c := fun _ => (a + b) / 2
      spec := by
        intro y
        fin_cases y <;>
          rw [FinProb.mass, FinProb.sliceSum, Finset.sum_filter, Finset.sum_filter,
            Fintype.sum_prod_type_right, Fintype.sum_prod_type_right] <;>
          simp [Finset.sum_ite_eq', Fin.sum_univ_two, P, X] <;>
          ring }
  have hslicevar : P.sliceVar Prod.fst X m 0 = (a - b) ^ 2 / 8 := by
    rw [FinProb.sliceVar, Finset.sum_filter, Fintype.sum_prod_type_right]
    simp [Finset.sum_ite_eq', Fin.sum_univ_two, X, P]
    ring
  refine ⟨P, X, m, hmass0, ?_, rfl, rfl, hslicevar, ?_⟩
  · rw [hmass0]; norm_num
  · rw [hslicevar]
    have hsq : 0 < (a - b) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hab)
    linarith

/-! ## Explicit witnesses for the total-variance order -/

/-- `Layer: L2`.

The deterministic-confidence arm `Ĝ_U`: two solve segments of mass `3/4` and `1/4`; greedy
scoring gives the deterministic confidence `1` on the first segment and `1/2` on the
second. `Y` is the segment (the solve text without the confidence label). -/
def estVarUProb : FinProb (Fin 2) where
  w := ![3 / 4, 1 / 4]
  nonneg := by
    intro i
    fin_cases i <;> norm_num
  total := by
    simp [Fin.sum_univ_two]
    norm_num

/-- The deterministic confidence channel of the `Ĝ_U` arm. -/
def estVarUX : Fin 2 → ℚ := ![1, 1 / 2]

/-- Conditional mean of the `Ĝ_U` arm: the greedy confidence itself. -/
def estVarUMean : FinProb.CondMean estVarUProb id estVarUX where
  c := estVarUX
  spec := by
    intro y
    fin_cases y <;>
      simp [FinProb.mass, FinProb.sliceSum, Finset.sum_filter, Finset.sum_ite_eq',
        estVarUProb, estVarUX]

/-- `Layer: L2`.

The label arm `Ĝ_R` on `Fin 2 × Fin 2` (`Y` = solve segment, second coordinate = label
draw): segment masses `3/4` and `1/4`, with equal branch mass `1/8` per label. -/
def estVarRProb : FinProb (Fin 2 × Fin 2) where
  w := fun ω => if ω.1 = 0 then 3 / 8 else 1 / 8
  nonneg := by
    intro ω
    split_ifs <;> norm_num
  total := by
    rw [Fintype.sum_prod_type]
    simp [Fin.sum_univ_two]
    norm_num

/-- Label values of witness A: two grid-aligned labels `9/20` and `1/2` with equal
conditional branch weight in every solve segment. -/
def estVarRAX : Fin 2 × Fin 2 → ℚ := fun ω => if ω.2 = 0 then 9 / 20 else 1 / 2

/-- Conditional mean of witness A: both slices have the same mean `19/40`, so the
between-slice variance `Var(E[X | Y])` vanishes. -/
def estVarRAMean : FinProb.CondMean estVarRProb Prod.fst estVarRAX where
  c := fun _ => 19 / 40
  spec := by
    intro y
    fin_cases y <;>
      simp [FinProb.mass, FinProb.sliceSum, Finset.sum_filter, Fintype.sum_prod_type_right,
        Finset.sum_ite_eq', Fin.sum_univ_two, estVarRProb, estVarRAX] <;>
      norm_num

/-- Label values of witness B: the two endpoint labels `0` and `1` with equal conditional
branch weight in every solve segment. -/
def estVarRBX : Fin 2 × Fin 2 → ℚ := fun ω => if ω.2 = 0 then 0 else 1

/-- Conditional mean of witness B: both slices have mean `1/2`. -/
def estVarRBMean : FinProb.CondMean estVarRProb Prod.fst estVarRBX where
  c := fun _ => 1 / 2
  spec := by
    intro y
    fin_cases y <;>
      simp [FinProb.mass, FinProb.sliceSum, Finset.sum_filter, Fintype.sum_prod_type_right,
        Finset.sum_ite_eq', Fin.sum_univ_two, estVarRProb, estVarRBX] <;>
      norm_num

/-- `Layer: L2` (witness A).

At this work point the deterministic arm has the **larger** total variance:
`Var(Ĝ_U) = 3/64` (two segments with greedy confidences `1` and `1/2`) while
`Var(Ĝ_R) = 1/1600` (per-slice labels `9/20`, `1/2`; both slice means equal `19/40`, so
the total variance is just the within-slice part). -/
theorem est_total_var_order_witness :
    estVarUProb.Var estVarUX = 3 / 64 ∧
    estVarRProb.Var estVarRAX = 1 / 1600 ∧
    estVarRProb.Var estVarRAX < estVarUProb.Var estVarUX := by
  have hU : estVarUProb.Var estVarUX = 3 / 64 := by
    have hE : estVarUProb.E estVarUX = 7 / 8 := by
      rw [FinProb.E]
      simp [Fin.sum_univ_two, estVarUProb, estVarUX]
      norm_num
    have hE2 : estVarUProb.E (fun ω => estVarUX ω ^ 2) = 13 / 16 := by
      rw [FinProb.E]
      simp [Fin.sum_univ_two, estVarUProb, estVarUX]
      norm_num
    rw [FinProb.var_eq, hE, hE2]
    norm_num
  have hR : estVarRProb.Var estVarRAX = 1 / 1600 := by
    have hE : estVarRProb.E estVarRAX = 19 / 40 := by
      rw [FinProb.E, Fintype.sum_prod_type]
      simp [Fin.sum_univ_two, estVarRProb, estVarRAX]
      norm_num
    have hE2 : estVarRProb.E (fun ω => estVarRAX ω ^ 2) = 181 / 800 := by
      rw [FinProb.E, Fintype.sum_prod_type]
      simp [Fin.sum_univ_two, estVarRProb, estVarRAX]
      norm_num
    rw [FinProb.var_eq, hE, hE2]
    norm_num
  refine ⟨hU, hR, ?_⟩
  rw [hU, hR]
  norm_num

/-- `Layer: L2` (witness B).

At this work point the label arm has the **larger** total variance:
`Var(Ĝ_R) = 1/4` (per-slice labels `0`, `1`; both slice means equal `1/2`) while
`Var(Ĝ_U) = 3/64` as in witness A. -/
theorem est_total_var_reverse_order_witness :
    estVarUProb.Var estVarUX = 3 / 64 ∧
    estVarRProb.Var estVarRBX = 1 / 4 ∧
    estVarUProb.Var estVarUX < estVarRProb.Var estVarRBX := by
  have hU : estVarUProb.Var estVarUX = 3 / 64 := by
    have hE : estVarUProb.E estVarUX = 7 / 8 := by
      rw [FinProb.E]
      simp [Fin.sum_univ_two, estVarUProb, estVarUX]
      norm_num
    have hE2 : estVarUProb.E (fun ω => estVarUX ω ^ 2) = 13 / 16 := by
      rw [FinProb.E]
      simp [Fin.sum_univ_two, estVarUProb, estVarUX]
      norm_num
    rw [FinProb.var_eq, hE, hE2]
    norm_num
  have hR : estVarRProb.Var estVarRBX = 1 / 4 := by
    have hE : estVarRProb.E estVarRBX = 1 / 2 := by
      rw [FinProb.E, Fintype.sum_prod_type]
      simp [Fin.sum_univ_two, estVarRProb, estVarRBX]
      norm_num
    have hE2 : estVarRProb.E (fun ω => estVarRBX ω ^ 2) = 1 / 2 := by
      rw [FinProb.E, Fintype.sum_prod_type]
      simp [Fin.sum_univ_two, estVarRProb, estVarRBX]
      norm_num
    rw [FinProb.var_eq, hE, hE2]
    norm_num
  refine ⟨hU, hR, ?_⟩
  rw [hU, hR]
  norm_num

/-- `Layer: L2` (headline reading of E3).

The conditional variances are **strictly ordered**: `Ĝ_U` is deterministic given the
solve segment (`sliceVar = 0` on every slice, `est_cond_var_zero_of_det`), while both
label arms have positive conditional variance on every slice. Nevertheless the total
variance difference has no fixed sign: witness A gives
`Var(Ĝ_R) < Var(Ĝ_U)` and witness B gives `Var(Ĝ_U) < Var(Ĝ_R)`. This conjunction is the
guarded form of "conditional variance ordering does not determine total variance order";
it never places an L2 statement next to an L1 quantity. -/
theorem est_cond_var_order_but_total_var_undetermined :
    (∀ y, estVarUProb.sliceVar id estVarUX estVarUMean y = 0) ∧
    (∀ y, 0 < estVarRProb.sliceVar Prod.fst estVarRAX estVarRAMean y) ∧
    (∀ y, 0 < estVarRProb.sliceVar Prod.fst estVarRBX estVarRBMean y) ∧
    estVarRProb.Var estVarRAX < estVarUProb.Var estVarUX ∧
    estVarUProb.Var estVarUX < estVarRProb.Var estVarRBX := by
  have hdet : estVarUProb.IsDetGiven id estVarUX := by
    intro ω ω' h
    rw [show ω = ω' from h]
  have hUzero := est_cond_var_zero_of_det estVarUProb id estVarUX estVarUMean hdet
  have hRA : ∀ y, 0 < estVarRProb.sliceVar Prod.fst estVarRAX estVarRAMean y := by
    intro y
    fin_cases y <;>
      simp [FinProb.sliceVar, Finset.sum_filter, Fintype.sum_prod_type_right,
        Finset.sum_ite_eq', Fin.sum_univ_two, estVarRProb, estVarRAX, estVarRAMean] <;>
      norm_num
  have hRB : ∀ y, 0 < estVarRProb.sliceVar Prod.fst estVarRBX estVarRBMean y := by
    intro y
    fin_cases y <;>
      simp [FinProb.sliceVar, Finset.sum_filter, Fintype.sum_prod_type_right,
        Finset.sum_ite_eq', Fin.sum_univ_two, estVarRProb, estVarRBX, estVarRBMean] <;>
      norm_num
  have hA := est_total_var_order_witness
  have hB := est_total_var_reverse_order_witness
  exact ⟨hUzero, hRA, hRB, hA.2.2, hB.2.2⟩

end Frontier

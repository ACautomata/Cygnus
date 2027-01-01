import Mathlib
import Frontier.Layers.Protocol

/-! # Frozen-rollout gradient estimators: bias, variance and signal for `K` rollouts on
a finite law (`d.E f`); no real log-ratio, clipping or framework wiring is claimed. -/
open scoped BigOperators
namespace Frontier
open FinProb
variable {Ω : Type} [Fintype Ω]

/-- Self-inclusive scaling: diagonal `g` and zero cross terms give expectation `(K-1)/K · g`. -/
theorem audit_self_inclusive_scaling (d : FinProb Ω) (K : ℕ) (hK : 0 < K)
    (X D : GroupIndex K → Ω → ℚ) (g : ℚ)
    (hdiag : ∀ i, d.E (fun ω => X i ω * D i ω) = g)
    (hcross : ∀ i j, i ≠ j → d.E (fun ω => X j ω * D i ω) = 0) :
    ∀ i, d.E (fun ω => (X i ω - (1 / (K : ℚ)) * ∑ j, X j ω) * D i ω)
      = ((K - 1 : ℕ) : ℚ) / (K : ℚ) * g := by
  intro i
  have hsum : d.E (fun ω => (∑ j, X j ω) * D i ω) = g := by
    rw [FinProb.E]; simp only [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm, Finset.sum_eq_single i]
    exacts [hdiag i, fun j _ hj => hcross i j hj.symm, fun h => absurd (Finset.mem_univ i) h]
  have key : d.E (fun ω => (X i ω - (1 / (K : ℚ)) * ∑ j, X j ω) * D i ω)
      = d.E (fun ω => X i ω * D i ω)
        - (1 / (K : ℚ)) * d.E (fun ω => (∑ j, X j ω) * D i ω) := by
    rw [FinProb.E, FinProb.E, FinProb.E, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun ω _ => by ring
  rw [key, hsum, hdiag i, Nat.cast_sub (Nat.succ_le_of_lt hK), Nat.cast_one]
  have hKq : (K : ℚ) ≠ 0 := by exact_mod_cast (Nat.pos_iff_ne_zero.mp hK)
  field_simp [hKq]
/-- Leave-one-out baseline is unbiased for `g` under the same diagonal and cross hypotheses. -/
theorem audit_loo_unbiased (d : FinProb Ω) (K : ℕ) (hK : 1 < K)
    (X D : GroupIndex K → Ω → ℚ) (g : ℚ)
    (hdiag : ∀ i, d.E (fun ω => X i ω * D i ω) = g)
    (hcross : ∀ i j, i ≠ j → d.E (fun ω => X j ω * D i ω) = 0) :
    ∀ i, d.E (fun ω => (X i ω - (1 / (((K - 1 : ℕ)) : ℚ))
        * ∑ j ∈ Finset.univ.erase i, X j ω) * D i ω) = g := by
  intro i
  rw [Nat.cast_sub (le_of_lt hK), Nat.cast_one]
  have hsum : d.E (fun ω => (∑ j ∈ Finset.univ.erase i, X j ω) * D i ω) = 0 := by
    rw [FinProb.E]; simp only [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_eq_zero fun j hj => hcross i j (Finset.ne_of_mem_erase hj).symm
  have key : d.E (fun ω => (X i ω - (1 / ((K : ℚ) - 1))
        * ∑ j ∈ Finset.univ.erase i, X j ω) * D i ω)
      = d.E (fun ω => X i ω * D i ω) - (1 / ((K : ℚ) - 1))
          * d.E (fun ω => (∑ j ∈ Finset.univ.erase i, X j ω) * D i ω) := by
    rw [FinProb.E, FinProb.E, FinProb.E, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun ω _ => by ring
  rw [key, hsum, mul_zero, sub_zero, hdiag i]
/-- Naively rescaling the self-inclusive baseline leaves bias `((K-2)/(K-1))·g`, not `g`. -/
theorem audit_scale_compensated_bias (d : FinProb Ω) (K : ℕ) (hK : 1 < K)
    (X D : GroupIndex K → Ω → ℚ) (g : ℚ)
    (hdiag : ∀ i, d.E (fun ω => X i ω * D i ω) = g)
    (hcross : ∀ i j, i ≠ j → d.E (fun ω => X j ω * D i ω) = 0) :
    ∀ i, d.E (fun ω => (X i ω - ((K : ℚ) / ((K : ℚ) - 1))
        * ((1 / (K : ℚ)) * ∑ j, X j ω)) * D i ω)
      = ((K : ℚ) - 2) / ((K : ℚ) - 1) * g := by
  intro i
  have hsum : d.E (fun ω => (∑ j, X j ω) * D i ω) = g := by
    rw [FinProb.E]; simp only [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm, Finset.sum_eq_single i]
    exacts [hdiag i, fun j _ hj => hcross i j hj.symm, fun h => absurd (Finset.mem_univ i) h]
  have key : d.E (fun ω => (X i ω - ((K : ℚ) / ((K : ℚ) - 1))
        * ((1 / (K : ℚ)) * ∑ j, X j ω)) * D i ω)
      = d.E (fun ω => X i ω * D i ω)
        - ((K : ℚ) / ((K : ℚ) - 1) * (1 / (K : ℚ)))
          * d.E (fun ω => (∑ j, X j ω) * D i ω) := by
    rw [FinProb.E, FinProb.E, FinProb.E, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun ω _ => by ring
  rw [key, hsum, hdiag i]
  have hK1 : (K : ℚ) - 1 ≠ 0 := sub_ne_zero.mpr (by exact_mod_cast hK.ne')
  have hK0 : (K : ℚ) ≠ 0 := by exact_mod_cast (lt_trans Nat.zero_lt_one hK).ne'
  field_simp
  ring
/-- A normalised weighted baseline is unbiased exactly when its expectation against `D i` vanishes. -/
theorem audit_weighted_baseline_unbiased_iff (d : FinProb Ω) (K : ℕ) (_hK : 0 < K)
    (X D : GroupIndex K → Ω → ℚ) (g : ℚ) (w : GroupIndex K → Ω → ℚ) (W : Ω → ℚ)
    (_hW : ∀ ω, W ω = ∑ j, w j ω) (_hW0 : ∀ ω, W ω ≠ 0)
    (hdiag : ∀ i, d.E (fun ω => X i ω * D i ω) = g) :
    ∀ i, d.E (fun ω => (X i ω - (∑ j, w j ω * X j ω) / W ω) * D i ω) = g
      ↔ d.E (fun ω => ((∑ j, w j ω * X j ω) / W ω) * D i ω) = 0 := by
  intro i
  have hid : d.E (fun ω => (X i ω - (∑ j, w j ω * X j ω) / W ω) * D i ω)
      = g - d.E (fun ω => ((∑ j, w j ω * X j ω) / W ω) * D i ω) := by
    have h : d.E (fun ω => (X i ω - (∑ j, w j ω * X j ω) / W ω) * D i ω)
        = d.E (fun ω => X i ω * D i ω)
          - d.E (fun ω => ((∑ j, w j ω * X j ω) / W ω) * D i ω) := by
      rw [FinProb.E, FinProb.E, FinProb.E, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun ω _ => by ring
    rw [h, hdiag i]
  rw [hid]
  constructor
  · intro h; linarith
  · intro h; rw [h, sub_zero]
/-- `Var G - Var (E[G | Y])` equals the sum of per-slice conditional variances. -/
theorem audit_rao_blackwell_variance_drop
    {κ : Type} [Fintype κ] [DecidableEq κ]
    (P : FinProb Ω) (Y : Ω → κ) (G : Ω → ℚ)
    (m : FinProb.CondMean P Y G) :
    P.Var G - P.Var (fun ω => m.c (Y ω)) = ∑ y, P.sliceVar Y G m y := by
  have hdev : ∀ y, ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * (G ω - m.c y) = 0 := by
    intro y
    have h : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * (G ω - m.c y))
        = P.sliceSum Y G y - P.mass Y y * m.c y := by
      rw [FinProb.sliceSum, FinProb.mass, Finset.sum_mul, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun ω _ => by ring
    rw [h, m.spec y, sub_self]
  have hcross : P.E (fun ω => 2 * ((G ω - m.c (Y ω)) * (m.c (Y ω) - P.E G))) = 0 := by
    rw [FinProb.E, ← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
      (fun ω => P.w ω * (2 * ((G ω - m.c (Y ω)) * (m.c (Y ω) - P.E G))))]
    refine Finset.sum_eq_zero fun y _ => ?_
    have hinner : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
          P.w ω * (2 * ((G ω - m.c (Y ω)) * (m.c (Y ω) - P.E G))))
        = 2 * (m.c y - P.E G) * ∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y),
            P.w ω * (G ω - m.c y) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun ω hω => by rw [(Finset.mem_filter.mp hω).2]; ring
    rw [hinner, hdev y, mul_zero]
  have hcosq : P.E (fun ω => (G ω - m.c (Y ω)) ^ 2) = ∑ y, P.sliceVar Y G m y := by
    rw [FinProb.E, ← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
      (fun ω => P.w ω * (G ω - m.c (Y ω)) ^ 2)]
    exact Finset.sum_congr rfl fun y _ => by
      rw [FinProb.sliceVar]
      exact Finset.sum_congr rfl fun ω hω => by rw [(Finset.mem_filter.mp hω).2]
  have hE : P.E (fun ω => m.c (Y ω)) = P.E G := by
    rw [FinProb.E, FinProb.E, ← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
      (fun ω => P.w ω * m.c (Y ω)), ← Finset.sum_fiberwise (Finset.univ : Finset Ω) Y
      (fun ω => P.w ω * G ω)]
    exact Finset.sum_congr rfl fun y _ => by
      have h : (∑ ω ∈ Finset.univ.filter (fun ω => Y ω = y), P.w ω * m.c (Y ω))
          = P.mass Y y * m.c y := by
        rw [FinProb.mass, Finset.sum_mul]
        exact Finset.sum_congr rfl fun ω hω => by rw [(Finset.mem_filter.mp hω).2]
      rw [h]
      exact m.spec y
  have hsecond : P.E (fun ω => (G ω - P.E G) ^ 2)
      = P.E (fun ω => (G ω - m.c (Y ω)) ^ 2)
        + P.E (fun ω => (m.c (Y ω) - P.E G) ^ 2) := by
    have h3 : ∀ a b c : Ω → ℚ, P.E (fun ω => a ω + b ω + c ω) = P.E a + P.E b + P.E c := by
      intro a b c
      simp only [FinProb.E, mul_add, Finset.sum_add_distrib]
    rw [show (fun ω => (G ω - P.E G) ^ 2) = fun ω => (G ω - m.c (Y ω)) ^ 2
        + 2 * ((G ω - m.c (Y ω)) * (m.c (Y ω) - P.E G)) + (m.c (Y ω) - P.E G) ^ 2 from
      funext fun ω => by ring]
    rw [h3, hcross, add_zero]
  have hVar2 : P.Var (fun ω => m.c (Y ω)) = P.E (fun ω => (m.c (Y ω) - P.E G) ^ 2) := by
    rw [FinProb.Var, hE]
  have htotal : P.Var G = (∑ y, P.sliceVar Y G m y) + P.Var (fun ω => m.c (Y ω)) := by
    rw [hVar2]
    change P.E (fun ω => (G ω - P.E G) ^ 2)
      = (∑ y, P.sliceVar Y G m y) + P.E (fun ω => (m.c (Y ω) - P.E G) ^ 2)
    rw [hsecond, hcosq]
  rw [htotal]
  ring
omit [Fintype Ω] in
/-- A constant group reward makes every self-inclusive and LOO advantage vanish identically. -/
theorem audit_zero_variance_group_no_signal (K : ℕ) (hK : 1 < K) (c : ℚ)
    (X : GroupIndex K → Ω → ℚ) (hconst : ∀ i ω, X i ω = c) (D : GroupIndex K → Ω → ℚ) :
    (∀ i ω, (X i ω - (1 / (K : ℚ)) * ∑ j, X j ω) * D i ω = 0)
      ∧ (∀ i ω, (X i ω - (1 / (((K - 1 : ℕ)) : ℚ))
          * ∑ j ∈ Finset.univ.erase i, X j ω) * D i ω = 0) := by
  have hKq : (K : ℚ) ≠ 0 := by exact_mod_cast (lt_trans Nat.zero_lt_one hK).ne'
  have hK1 : (K : ℚ) - 1 ≠ 0 := sub_ne_zero.mpr (by exact_mod_cast hK.ne')
  have hsum : ∀ ω, ∑ j, X j ω = (K : ℚ) * c := by
    intro ω
    simp [hconst, Finset.sum_const, nsmul_eq_mul]
  have herase : ∀ (i : GroupIndex K) ω,
      ∑ j ∈ Finset.univ.erase i, X j ω = ((K : ℚ) - 1) * c := by
    intro i ω
    rw [Finset.sum_erase_eq_sub (Finset.mem_univ i), hsum ω, hconst i ω]
    ring
  constructor
  · intro i ω
    rw [hsum ω, hconst i ω]
    field_simp
    ring
  · intro i ω
    rw [herase i ω, hconst i ω, Nat.cast_sub (le_of_lt hK), Nat.cast_one]
    field_simp
    ring

end Frontier

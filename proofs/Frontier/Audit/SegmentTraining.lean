import Mathlib

/-! # rubric-rlcr-st: finite joint segment-training algebra: centered advantage, masked
token sums, joint objective; not PPO unbiasedness, differentiability, FSDP or training gain. -/
namespace Frontier

structure SegmentRow where
  reward : ℚ
  token : List ℚ
  mask : List Bool
def segmentEffective (row : SegmentRow) : ℚ :=
  (row.mask.map fun selected => if selected then (1 : ℚ) else 0).sum
def segmentTokenSum (row : SegmentRow) : ℚ :=
  ((row.token.zip row.mask).map fun item => if item.2 then item.1 else 0).sum
def segmentAdvantage (rows : List SegmentRow) (row : SegmentRow) : ℚ :=
  row.reward - (rows.map SegmentRow.reward).sum / rows.length
def segmentJoint (solve scoring : List SegmentRow) (weight : ℚ) : ℚ :=
  (solve.map segmentTokenSum).sum / (solve.map segmentEffective).sum +
    weight * ((scoring.map segmentTokenSum).sum / (scoring.map segmentEffective).sum)
/-- Centering a finite reward list subtracts its length times the constant. -/
theorem segment_centered_sum (rewards : List ℚ) (constant : ℚ) :
    (rewards.map (fun reward => reward - constant)).sum =
      rewards.sum - rewards.length * constant := by
  induction rewards with
  | nil => simp
  | cons head tail ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
      rw [ih]
      ring
/-- Advantages of a nonempty separated group sum to zero. -/
theorem segment_advantage_sum_zero (rows : List SegmentRow) (hnonempty : rows ≠ []) :
    (rows.map (segmentAdvantage rows)).sum = 0 := by
  have hlength : (rows.length : ℚ) ≠ 0 := by
    exact_mod_cast (List.length_pos_iff.mpr hnonempty).ne'
  unfold segmentAdvantage
  change (rows.map ((fun reward : ℚ =>
    reward - (rows.map SegmentRow.reward).sum / rows.length) ∘ SegmentRow.reward)).sum = 0
  rw [← List.map_map, segment_centered_sum]
  simp only [List.length_map]
  field_simp
  ring
/-- An all-false mask contributes no masked token numerator. -/
theorem segment_zero_mask_no_token_contribution (reward : ℚ) (tokens : List ℚ) :
    segmentTokenSum ⟨reward, tokens, List.replicate tokens.length false⟩ = 0 := by
  unfold segmentTokenSum
  induction tokens with
  | nil => rfl
  | cons head tail ih =>
      simp only [List.length_cons, List.replicate_succ, List.zip_cons_cons,
        List.map_cons, Bool.false_eq_true, ↓reduceIte, List.sum_cons]
      rw [ih, add_zero]
/-- An all-false mask leaves the row reward field intact. -/
theorem segment_zero_mask_retains_reward (reward : ℚ) (tokens : List ℚ) :
    (⟨reward, tokens, List.replicate tokens.length false⟩ : SegmentRow).reward = reward := rfl
/-- At weight `1` the joint objective is the sum of the two segment token means. -/
theorem segment_joint_main_arm (solve scoring : List SegmentRow) :
    segmentJoint solve scoring 1 =
      (solve.map segmentTokenSum).sum / (solve.map segmentEffective).sum +
        (scoring.map segmentTokenSum).sum / (scoring.map segmentEffective).sum := by
  unfold segmentJoint
  ring
/-- An all-invalid group has zero token numerator and zero effective-token denominator. -/
theorem segment_invalid_group_zero_loss (rows : List SegmentRow)
    (hmasked : ∀ row ∈ rows, row.mask = List.replicate row.token.length false) :
    (rows.map segmentTokenSum).sum = 0 ∧ (rows.map segmentEffective).sum = 0 := by
  have htoken : ∀ row ∈ rows, segmentTokenSum row = 0 := by
    intro row hrow
    have hmask := hmasked row hrow
    cases row with
    | mk reward token mask =>
        simp only at hmask
        rw [hmask]
        exact segment_zero_mask_no_token_contribution reward token
  have heffective : ∀ row ∈ rows, segmentEffective row = 0 := by
    intro row hrow
    unfold segmentEffective
    rw [hmasked row hrow]
    simp
  have h1 : rows.map segmentTokenSum = rows.map (fun _ => (0 : ℚ)) := List.map_congr_left htoken
  have h2 : rows.map segmentEffective = rows.map (fun _ => (0 : ℚ)) :=
    List.map_congr_left heffective
  simp [h1, h2]
/-- Concatenating micro-batches adds their masked token numerators. -/
theorem segment_microbatch_numerator_concat (left right : List SegmentRow) :
    ((left ++ right).map segmentTokenSum).sum =
      (left.map segmentTokenSum).sum + (right.map segmentTokenSum).sum := by
  simp
/-- A shared denominator commutes with concatenating the two micro-batch numerators. -/
theorem segment_microbatch_token_mean_invariant
    (left right : List SegmentRow) (denominator : ℚ) :
    (left.map segmentTokenSum).sum / denominator +
      (right.map segmentTokenSum).sum / denominator =
        ((left ++ right).map segmentTokenSum).sum / denominator := by
  rw [segment_microbatch_numerator_concat]
  ring
/-- Multiplying the joint square by the DP size restores the local sum of squares. -/
theorem segment_gradient_dp_square_scale (dp : ℚ) (hdp : dp ≠ 0)
    (localSolveSquare localScoringSquare jointSquare : ℚ)
    (hjoint : jointSquare = (localSolveSquare + localScoringSquare) / dp) :
    dp * jointSquare = localSolveSquare + localScoringSquare := by
  rw [hjoint]
  field_simp
/-- Disjoint solve/scoring support splits the joint sum of squares into the two sums. -/
theorem segment_disjoint_gradient_square_sum (solve scoring : List ℚ)
    (hlength : solve.length = scoring.length)
    (hsolve : ∀ left right, (left, right) ∈ solve.zip scoring → left ≠ 0 → right = 0)
    (hscoring : ∀ left right, (left, right) ∈ solve.zip scoring → right ≠ 0 → left = 0) :
    ((solve.zip scoring).map (fun item => (item.1 + item.2) ^ 2)).sum =
      (solve.map (fun value => value ^ 2)).sum +
        (scoring.map (fun value => value ^ 2)).sum := by
  have hpoint : ((solve.zip scoring).map (fun item => (item.1 + item.2) ^ 2)).sum
      = ((solve.zip scoring).map (fun item => item.1 ^ 2 + item.2 ^ 2)).sum := by
    refine congrArg List.sum (List.map_congr_left fun item hmem => ?_)
    obtain ⟨a, b⟩ := item
    have hb : b ≠ 0 → a = 0 := hscoring a b hmem
    by_cases ha : a = 0
    · simp [ha]
    · simp [hsolve a b hmem ha]
  have hsum : ∀ (l : List (ℚ × ℚ)),
      (l.map (fun p : ℚ × ℚ => p.1 ^ 2 + p.2 ^ 2)).sum
        = (l.map (fun p : ℚ × ℚ => p.1 ^ 2)).sum
          + (l.map (fun p : ℚ × ℚ => p.2 ^ 2)).sum := by
    intro l
    induction l with
    | nil => simp
    | cons p t ih => simp only [List.map_cons, List.sum_cons, ih]; ring
  have hfst : ((solve.zip scoring).map (fun p : ℚ × ℚ => p.1 ^ 2)).sum
      = (solve.map (fun value => value ^ 2)).sum := by
    have h : (solve.zip scoring).map (fun p : ℚ × ℚ => p.1 ^ 2)
        = ((solve.zip scoring).map Prod.fst).map (fun value : ℚ => value ^ 2) := by
      rw [List.map_map]; rfl
    rw [h, List.map_fst_zip (le_of_eq hlength)]
  have hsnd : ((solve.zip scoring).map (fun p : ℚ × ℚ => p.2 ^ 2)).sum
      = (scoring.map (fun value => value ^ 2)).sum := by
    have h : (solve.zip scoring).map (fun p : ℚ × ℚ => p.2 ^ 2)
        = ((solve.zip scoring).map Prod.snd).map (fun value : ℚ => value ^ 2) := by
      rw [List.map_map]; rfl
    rw [h, List.map_snd_zip (le_of_eq hlength.symm)]
  rw [hpoint, hsum (solve.zip scoring), hfst, hsnd]

end Frontier

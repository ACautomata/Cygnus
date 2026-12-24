import Mathlib

/-!
# rubric-rlcr-st: finite joint segment-training algebra

`Layer: L3` (finite policy-gradient accounting).

This module models only the arithmetic implemented by
`cygnus/reward/segment_training.py` and `cygnus/adapters/segment_actor.py`.
It does not assert PPO unbiasedness, differentiability of a neural network,
correctness of FSDP, or empirical training improvement.

The token values below are arbitrary finite rational surrogate contributions.
A binary mask selects effective tokens; an invalid scoring row can therefore
keep a reward in group statistics while contributing no token term.
-/

namespace Frontier

/-- One finite training row: a reward, token contributions and binary masks. -/
structure SegmentRow where
  reward : ℚ
  token : List ℚ
  mask : List Bool

/-- Effective tokens, with an invalid token excluded rather than shortened. -/
def segmentEffective (row : SegmentRow) : ℚ :=
  ((row.mask.map (fun selected => if selected then (1 : ℚ) else 0))).sum

/-- Masked token sum, used before division by the shared denominator. -/
def segmentTokenSum (row : SegmentRow) : ℚ :=
  ((row.token.zip row.mask).map (fun item =>
    if item.2 then item.1 else 0)).sum

/-- Mean-centred GRPO advantage for one already separated segment group. -/
def segmentAdvantage (rows : List SegmentRow) (row : SegmentRow) : ℚ :=
  row.reward - (rows.map SegmentRow.reward).sum / rows.length

/-- Joint token-mean value with independent effective-token denominators. -/
def segmentJoint (solve scoring : List SegmentRow) (weight : ℚ) : ℚ :=
  (solve.map segmentTokenSum).sum / (solve.map segmentEffective).sum +
    weight * ((scoring.map segmentTokenSum).sum /
      (scoring.map segmentEffective).sum)

/-- Subtracting one constant from a finite list subtracts it once per row. -/
theorem segment_centered_sum (rewards : List ℚ) (constant : ℚ) :
    (rewards.map (fun reward => reward - constant)).sum =
      rewards.sum - rewards.length * constant := by
  induction rewards with
  | nil => simp
  | cons head tail ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add,
        Nat.cast_one]
      rw [ih]
      ring

/-- Every mean-centred group has exactly zero total advantage. -/
theorem segment_advantage_sum_zero (rows : List SegmentRow)
    (hnonempty : rows ≠ []) :
    (rows.map (segmentAdvantage rows)).sum = 0 := by
  have hlength : (rows.length : ℚ) ≠ 0 := by
    have hpos := (List.length_pos_iff.mpr hnonempty).ne'
    exact_mod_cast hpos
  unfold segmentAdvantage
  change (rows.map ((fun reward : ℚ =>
    reward - (rows.map SegmentRow.reward).sum / rows.length) ∘
      SegmentRow.reward)).sum = 0
  rw [← List.map_map, segment_centered_sum]
  simp only [List.length_map]
  field_simp
  ring

/-- An all-zero mask contributes exactly zero even when its reward is nonzero. -/
theorem segment_zero_mask_no_token_contribution
    (reward : ℚ) (tokens : List ℚ) :
    segmentTokenSum ⟨reward, tokens, List.replicate tokens.length false⟩ = 0 := by
  unfold segmentTokenSum
  induction tokens with
  | nil => rfl
  | cons head tail ih =>
      simp only [List.length_cons, List.replicate_succ, List.zip_cons_cons,
        List.map_cons, Bool.false_eq_true, ↓reduceIte, List.sum_cons]
      rw [ih, add_zero]

/-- A masked row still has its original reward for group statistics. -/
theorem segment_zero_mask_retains_reward
    (reward : ℚ) (tokens : List ℚ) :
    (⟨reward, tokens, List.replicate tokens.length false⟩ : SegmentRow).reward = reward := by
  rfl

/-- The main-arm weight gives the literal `L_solve + L_scoring` objective. -/
theorem segment_joint_main_arm (solve scoring : List SegmentRow) :
    segmentJoint solve scoring 1 =
      (solve.map segmentTokenSum).sum / (solve.map segmentEffective).sum +
        (scoring.map segmentTokenSum).sum /
          (scoring.map segmentEffective).sum := by
  unfold segmentJoint
  ring

/-- An all-invalid segment has zero token numerator and zero denominator. -/
theorem segment_invalid_group_zero_loss
    (rows : List SegmentRow)
    (hmasked : ∀ row ∈ rows, row.mask = List.replicate row.token.length false) :
    (rows.map segmentTokenSum).sum = 0 ∧
      (rows.map segmentEffective).sum = 0 := by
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
  have hmap : rows.map (fun row => (segmentTokenSum row, segmentEffective row)) =
      rows.map (fun _ => (0, 0)) := by
    apply List.map_congr_left
    intro row hrow
    rw [htoken row hrow, heffective row hrow]
  have htoken_map : rows.map segmentTokenSum = rows.map (fun _ => (0 : ℚ)) := by
    apply List.map_congr_left
    exact htoken
  have heffective_map : rows.map segmentEffective = rows.map (fun _ => (0 : ℚ)) := by
    apply List.map_congr_left
    exact heffective
  rw [htoken_map, heffective_map]
  simp

/-- Concatenating micro batches preserves the numerator used by token-mean. -/
theorem segment_microbatch_numerator_concat
    (left right : List SegmentRow) :
    ((left ++ right).map segmentTokenSum).sum =
      (left.map segmentTokenSum).sum + (right.map segmentTokenSum).sum := by
  simp

/-- With one shared denominator, split token means add to the whole mean. -/
theorem segment_microbatch_token_mean_invariant
    (left right : List SegmentRow) (denominator : ℚ) :
    (left.map segmentTokenSum).sum / denominator +
      (right.map segmentTokenSum).sum / denominator =
        ((left ++ right).map segmentTokenSum).sum / denominator := by
  rw [segment_microbatch_numerator_concat]
  ring

/-- A mean-of-squares joint norm scales back to the sum-of-squares norm. -/
theorem segment_gradient_dp_square_scale (dp : ℚ) (hdp : dp ≠ 0)
    (localSolveSquare localScoringSquare jointSquare : ℚ)
    (hjoint : jointSquare = (localSolveSquare + localScoringSquare) / dp) :
    dp * jointSquare = localSolveSquare + localScoringSquare := by
  rw [hjoint]
  field_simp

/-- Disjoint supports make the joint squared norm additive. -/
theorem segment_disjoint_gradient_square_sum (solve scoring : List ℚ)
    (hlength : solve.length = scoring.length)
    (hsolve : ∀ left right, (left, right) ∈ solve.zip scoring →
      left ≠ 0 → right = 0)
    (hscoring : ∀ left right, (left, right) ∈ solve.zip scoring →
      right ≠ 0 → left = 0) :
    ((solve.zip scoring).map (fun item =>
      (item.1 + item.2) ^ 2)).sum =
      (solve.map (fun value => value ^ 2)).sum +
        (scoring.map (fun value => value ^ 2)).sum := by
  induction solve generalizing scoring with
  | nil =>
      cases scoring with
      | nil => simp
      | cons right scoringTail => simp at hlength
  | cons left solveTail ih =>
      cases scoring with
      | nil => simp at hlength
      | cons right scoringTail =>
          have hleft : left ≠ 0 → right = 0 := by
            intro hnonzero
            exact hsolve left right (by simp) hnonzero
          have hright : right ≠ 0 → left = 0 := by
            intro hnonzero
            exact hscoring left right (by simp) hnonzero
          have htail_length : solveTail.length = scoringTail.length := by
            simpa using hlength
          have htail : ((solveTail.zip scoringTail).map (fun item =>
              (item.1 + item.2) ^ 2)).sum =
              (solveTail.map (fun value => value ^ 2)).sum +
                (scoringTail.map (fun value => value ^ 2)).sum := by
            apply ih scoringTail htail_length
            · intro a b hab
              exact hsolve a b (by simp [hab])
            · intro a b hab
              exact hscoring a b (by simp [hab])
          simp only [List.zip_cons_cons, List.map_cons, List.sum_cons]
          rw [htail]
          by_cases hleftzero : left = 0
          · rw [hleftzero]
            simp
            ring
          · rw [hleft hleftzero]
            simp
            ring

/-- The concrete adapter example has joint value `-(18/8 + 9/3) = -21/4`. -/
theorem segment_joint_worked_example :
    (-(18 : ℚ) / 8) + (-(9 : ℚ) / 3) = -(21 : ℚ) / 4 := by
  norm_num

/-- Separating groups is material: mixing rewards changes the solve advantage. -/
theorem segment_mixed_group_counterexample :
    segmentAdvantage [⟨2, [], []⟩, ⟨0, [], []⟩] ⟨2, [], []⟩ = 1 ∧
    segmentAdvantage [⟨2, [], []⟩, ⟨0, [], []⟩, ⟨0, [], []⟩]
      ⟨2, [], []⟩ ≠ 1 := by
  norm_num [segmentAdvantage]

end Frontier

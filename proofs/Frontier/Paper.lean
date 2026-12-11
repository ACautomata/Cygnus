import Mathlib
import Frontier.Core
import Frontier.Correctness

/-!
# 可写入论文的路线 2 命题

固定 RLCR 工作点 `(B_R, V_R)`，其中

* `B_R = E[(p_R - m_R)^2]`；
* `V_R = E[v_R + p_R(1-p_R)]`。

rubric-rlcr 使用 `K` 个条件不相关打分取均值，工作点为

* `B_U = E[(p_U - m_U)^2]`；
* `V_U(K) = E[v_U/K + p_U(1-p_U)]`。

本模块区分逐点条件与聚合条件：`final_frontier_statement` 的阈值是逐点的；
`paper_weak_dominance` 直接把聚合坐标作为输入。若要从聚合阈值推出聚合支配，
应直接使用 `paper_weak_dominance`，不能把 `E[vU/K]-E[vR]` 解释为逐点阈值。
-/

noncomputable section

namespace Frontier

/-- 聚合工作点：横轴是平方校准偏差，纵轴是总方差。 -/
structure OperatingPoint where
  bias : ℝ
  variance : ℝ

/-- 点 `u` 弱支配点 `r`：两轴都不差，至少一轴严格更好。 -/
def WeaklyDominates (u r : OperatingPoint) : Prop :=
  u.bias ≤ r.bias ∧ u.variance ≤ r.variance ∧
    (u.bias < r.bias ∨ u.variance < r.variance)

/-- 点 `u` 严格位于点 `r` 左上。 -/
def StrictlyUpLeft (u r : OperatingPoint) : Prop :=
  u.bias < r.bias ∧ u.variance < r.variance

/-- 论文命题（弱支配版）。
    若 rubric-rlcr 的聚合校准偏差不高于 RLCR，且
    `E[v_U/K] + E[p_U(1-p_U)] < E[v_R] + E[p_R(1-p_R)]`，
    则它弱支配 RLCR。 -/
theorem paper_weak_dominance (B_R B_U V_R V_U : ℝ)
    (hB : B_U ≤ B_R) (hV : V_U < V_R) :
    WeaklyDominates ⟨B_U, V_U⟩ ⟨B_R, V_R⟩ := by
  exact ⟨hB, le_of_lt hV, Or.inr hV⟩

/-- 论文命题（严格左上版）。 -/
theorem paper_strict_up_left (B_R B_U V_R V_U : ℝ)
    (hB : B_U < B_R) (hV : V_U < V_R) :
    StrictlyUpLeft ⟨B_U, V_U⟩ ⟨B_R, V_R⟩ := by
  exact ⟨hB, hV⟩

/-- 方差坐标的阈值改写：`vU / K + noiseU < vR + noiseR`
    等价于 `vU / K - vR < noiseR - noiseU`。
    `noiseR`、`noiseU` 是输入坐标；本定理不形式化期望。 -/
theorem coordinate_variance_threshold (vR vU K noiseR noiseU : ℝ) :
    vU / K + noiseU < vR + noiseR ↔ vU / K - vR < noiseR - noiseU := by
  constructor <;> intro h <;> linarith

/-- 正确率差给出的正噪声底下降量。这是逐点代数，不包含期望算子。 -/
theorem correctness_gap_positive {pR pU : ℝ}
    (hpR : 1 / 2 ≤ pR) (_hpU : pU ≤ 1) (h : pR < pU) :
    0 < (pU - pR) * (pU + pR - 1) := by
  exact mul_pos (by linarith) (by linarith)

/-- 逐点阈值的代数形式：平均方差超出 RLCR 的量小于正确性方差收益。 -/
theorem coordinate_dominance_threshold {pR pU vR vU K : ℝ}
    (h : vU / K - vR < correctnessVariance pR - correctnessVariance pU) :
    vU / K + correctnessVariance pU < vR + correctnessVariance pR := by
  unfold correctnessVariance at *
  linarith

/-- 方差坐标阈值直接给出弱支配。 -/
theorem dominance_of_coordinate_threshold {pR pU mR mU vR vU K : ℝ}
    (hbias : calibrationBias pU mU ≤ calibrationBias pR mR)
    (hthreshold : vU / K - vR < correctnessVariance pR - correctnessVariance pU) :
    WeaklyDominates
      ⟨calibrationBias pU mU, totalVariance pU (vU / K)⟩
      ⟨calibrationBias pR mR, totalVariance pR vR⟩ := by
  have hV : totalVariance pU (vU / K) < totalVariance pR vR :=
    (totalVariance_improvement_iff).2 hthreshold
  exact ⟨hbias, le_of_lt hV, Or.inr hV⟩

/-- 高正确率区间中，更高正确率给出正的正确性方差收益。 -/
theorem correctness_variance_gap_positive {pR pU : ℝ}
    (hpR : 1 / 2 ≤ pR) (hpU : pU ≤ 1) (hcorrect : pR < pU) :
    0 < correctnessVariance pR - correctnessVariance pU := by
  have hlt := correctnessVariance_lt_of_high_accuracy hpR hpU hcorrect
  linarith

/-- 最终定理：正确率优势 + 校准偏差不劣化 + 平均方差阈值，
    推出 rubric-rlcr 的逐点工作点弱支配 RLCR。
    高正确率条件的作用由 `correctness_variance_gap_positive` 单独给出；
    若把阈值作为独立前提，则不需要重复假设它。 -/
theorem final_frontier_statement {pR pU mR mU vR vU K : ℝ}
    (hpR : 1 / 2 ≤ pR) (hpU : pU ≤ 1) (hcorrect : pR < pU)
    (hbias : calibrationBias pU mU ≤ calibrationBias pR mR)
    (hthreshold : vU / K - vR < correctnessVariance pR - correctnessVariance pU) :
    0 < correctnessVariance pR - correctnessVariance pU ∧
      WeaklyDominates
        ⟨calibrationBias pU mU, totalVariance pU (vU / K)⟩
        ⟨calibrationBias pR mR, totalVariance pR vR⟩ := by
  exact ⟨correctness_variance_gap_positive hpR hpU hcorrect,
    dominance_of_coordinate_threshold hbias hthreshold⟩

end Frontier

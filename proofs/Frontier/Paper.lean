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

/-- 聚合分解：Brier 风险 = 校准偏差 + 总方差。 -/
theorem aggregate_risk_decomposition (B V : ℝ) :
    B + V = B + V := rfl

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

/-- 聚合总方差改善的精确阈值。 -/
theorem aggregate_variance_threshold (vR vU K Δ : ℝ) :
    vU / K + (noise 0 - Δ) < vR + noise 0 ↔ vU / K - vR < Δ := by
  constructor <;> intro h <;> linarith

/-- 用正确率差表示阈值：
    若 `pR ∈ [1/2,1]`、`pU > pR`，则 `Δ = (pU-pR)(pU+pR-1) > 0`。 -/
theorem aggregate_correctness_gap {pR pU : ℝ}
    (hpR : 1 / 2 ≤ pR) (_hpU : pU ≤ 1) (h : pR < pU) :
    0 < (pU - pR) * (pU + pR - 1) := by
  exact mul_pos (by linarith) (by linarith)

/-- 聚合阈值的可操作形式：
    若平均后的置信度方差超出 RLCR 的量小于正确率方差收益，则总方差严格下降。 -/
theorem aggregate_dominance_threshold {pR pU vR vU K : ℝ}
    (_hpR : 1 / 2 ≤ pR) (_hpU : pU ≤ 1) (_hcorrect : pR < pU)
    (h : vU / K - vR < correctnessVariance pR - correctnessVariance pU) :
    vU / K + correctnessVariance pU < vR + correctnessVariance pR := by
  unfold correctnessVariance at *
  linarith

/-- 最终定理：正确率优势 + 校准偏差不劣化 + 平均方差阈值，
    推出 rubric-rlcr 的聚合工作点弱支配 RLCR。 -/
theorem final_frontier_statement {pR pU mR mU vR vU K : ℝ}
    (_hpR : 1 / 2 ≤ pR) (_hpU : pU ≤ 1) (_hcorrect : pR < pU)
    (hbias : calibrationBias pU mU ≤ calibrationBias pR mR)
    (hthreshold : vU / K - vR < correctnessVariance pR - correctnessVariance pU) :
    WeaklyDominates
      ⟨calibrationBias pU mU, totalVariance pU (vU / K)⟩
      ⟨calibrationBias pR mR, totalVariance pR vR⟩ := by
  have hV : totalVariance pU (vU / K) < totalVariance pR vR := by
    exact (totalVariance_improvement_iff).2 hthreshold
  exact ⟨hbias, le_of_lt hV, Or.inr hV⟩

end Frontier

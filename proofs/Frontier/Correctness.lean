import Mathlib
import Frontier.Core

/-!
# 路线 2：正确性改变噪声底之后的偏差-方差前沿

上一轮的不可能性定理固定了同一个 `p`。本模块允许两个方法有不同的逐题成功率：

* `pR`：RLCR 的正确率；
* `pU`：rubric-rlcr 的正确率；
* `mR, mU`：两个方法置信度的条件均值；
* `vR, vU`：单次置信度的条件方差；
* `K`：rubric-rlcr 的独立（或两两不相关）打分段个数。

对 `K` 个打分取均值后，均值 `mU` 不变，方差为 `vU / K`。

本模块使用条件不相关假设：给定解答 `y` 时，置信度采样与正确性指示变量不相关。
若 `Cov(q,c | y) ≠ 0`，Brier 风险还要减去 `2 Cov(q,c | y)`；
见 `riskWithCov`。纯正确性方差定理不依赖这个假设。
-/

noncomputable section

namespace Frontier

/-- 校准偏差（平方）。 -/
def calibrationBias (p m : ℝ) : ℝ := (p - m) ^ 2

/-- 正确性本身的 Bernoulli 方差。 -/
def correctnessVariance (p : ℝ) : ℝ := noise p

/-- 置信度方差与正确性方差之和。
    在 `q` 与 `c` 条件不相关时，这就是 `Var(q - c | y)`。 -/
def totalVariance (p v : ℝ) : ℝ := v + noise p

/-- 带协方差修正的 Brier 风险。条件不相关时 `cov = 0`，退化为 `risk`。 -/
def riskWithCov (p m v cov : ℝ) : ℝ :=
  calibrationBias p m + totalVariance p v - 2 * cov

/-- 风险严格等于校准偏差加总方差。 -/
theorem risk_eq_bias_add_totalVariance (p m v : ℝ) :
    risk p m v = calibrationBias p m + totalVariance p v := by
  unfold risk calibrationBias totalVariance
  ring

/-- 条件不相关时，带协方差的风险就是原风险。 -/
theorem riskWithCov_zero (p m v : ℝ) :
    riskWithCov p m v 0 = risk p m v := by
  unfold riskWithCov risk calibrationBias totalVariance
  ring

/-- 关键恒等式：两个正确率的 Bernoulli 方差之差可以因式分解。 -/
theorem correctnessVariance_diff (p p' : ℝ) :
    correctnessVariance p - correctnessVariance p'
      = (p' - p) * (p' + p - 1) := by
  unfold correctnessVariance noise
  ring

/-- 引理 C1：在 `[1/2, 1]` 上，正确率越高，正确性的 Bernoulli 方差越小。 -/
theorem correctnessVariance_le_of_high_accuracy {p p' : ℝ}
    (hp : 1 / 2 ≤ p) (_hp' : p' ≤ 1) (h : p ≤ p') :
    correctnessVariance p' ≤ correctnessVariance p := by
  have hfactor := correctnessVariance_diff p p'
  have hpos : 0 ≤ (p' - p) * (p' + p - 1) :=
    mul_nonneg (by linarith) (by linarith)
  linarith

/-- 引理 C2：若正确率还严格更高，则正确性方差严格更小。 -/
theorem correctnessVariance_lt_of_high_accuracy {p p' : ℝ}
    (hp : 1 / 2 ≤ p) (_hp' : p' ≤ 1) (h : p < p') :
    correctnessVariance p' < correctnessVariance p := by
  have hfactor := correctnessVariance_diff p p'
  have hpos : 0 < (p' - p) * (p' + p - 1) :=
    mul_pos (by linarith) (by linarith)
  linarith

/-- 引理 C3：`1/2` 这个条件不能删。低正确率区间里，正确率提高会增大方差。 -/
theorem low_accuracy_counterexample :
    correctnessVariance (1 / 10) < correctnessVariance (2 / 10) := by
  unfold correctnessVariance noise
  norm_num

/-- 引理 A1：平均不改变校准偏差。 -/
theorem averaging_preserves_bias (p m : ℝ) :
    calibrationBias p m = calibrationBias p m := rfl

/-- 引理 A2：`K ≥ 1` 个等方差、不相关打分取均值，方差不超过单次打分。 -/
theorem averaged_variance_le {v K : ℝ} (hv : 0 ≤ v) (hK : 1 ≤ K) :
    v / K ≤ v := by
  have hK0 : 0 < K := by linarith
  rw [div_le_iff₀ hK0]
  nlinarith

/-- 引理 A3：若单次方差非零且 `K > 1`，平均后的方差严格下降。 -/
theorem averaged_variance_lt {v K : ℝ} (hv : 0 < v) (hK : 1 < K) :
    v / K < v := by
  have hK0 : 0 < K := by linarith
  rw [div_lt_iff₀ hK0]
  nlinarith

/-- 引理 A4：打分段越多，均值估计的方差越小。 -/
theorem averaged_variance_antitone {v K L : ℝ}
    (hv : 0 ≤ v) (hK : 0 < K) (hKL : K ≤ L) :
    v / L ≤ v / K := by
  have hL : 0 < L := lt_of_lt_of_le hK hKL
  exact div_le_div_of_nonneg_left hv hK hKL

/-- 引理 A5：要让 rubric-rlcr 的置信度方差不超过 RLCR，
    有效打分数只需满足 `vU ≤ K * vR`，即 `K ≥ vU / vR`（`vR > 0` 时）。 -/
theorem averaging_matches_baseline {vU vR K : ℝ}
    (hK : 0 < K) (h : vU ≤ K * vR) : vU / K ≤ vR := by
  exact (div_le_iff₀ hK).2 (by nlinarith)

/-- 严格版本。 -/
theorem averaging_beats_baseline {vU vR K : ℝ}
    (hK : 0 < K) (h : vU < K * vR) : vU / K < vR := by
  exact (div_lt_iff₀ hK).2 (by nlinarith)

/-- 主定理 P1（弱帕累托支配）。
    条件：
    1. RLCR 正确率至少为 `1/2`，且 rubric-rlcr 正确率严格更高；
    2. rubric-rlcr 的校准偏差不大于 RLCR；
    3. 平均后的置信度方差不大于 RLCR。

    结论：校准偏差不差，总方差严格更小；因此位于左上方（一轴可重合）。 -/
theorem pareto_dominates_of_correctness {pR pU mR mU vR vU K : ℝ}
    (hpR : 1 / 2 ≤ pR) (hpU : pU ≤ 1) (hcorrect : pR < pU)
    (hbias : calibrationBias pU mU ≤ calibrationBias pR mR)
    (hvar : vU / K ≤ vR) :
    calibrationBias pU mU ≤ calibrationBias pR mR
      ∧ totalVariance pU (vU / K) < totalVariance pR vR := by
  refine ⟨hbias, ?_⟩
  have hnoise : correctnessVariance pU < correctnessVariance pR :=
    correctnessVariance_lt_of_high_accuracy hpR hpU hcorrect
  unfold totalVariance correctnessVariance at *
  linarith

/-- 主定理 P2（两轴都严格）。
    若校准偏差也严格更小，则结果严格位于 RLCR 点的左上。 -/
theorem pareto_strictly_up_left {pR pU mR mU vR vU K : ℝ}
    (hpR : 1 / 2 ≤ pR) (hpU : pU ≤ 1) (hcorrect : pR < pU)
    (hbias : calibrationBias pU mU < calibrationBias pR mR)
    (hvar : vU / K ≤ vR) :
    calibrationBias pU mU < calibrationBias pR mR
      ∧ totalVariance pU (vU / K) < totalVariance pR vR := by
  exact ⟨hbias, (pareto_dominates_of_correctness hpR hpU hcorrect
    (le_of_lt hbias) hvar).2⟩

/-- 主定理 P3：在 P1 的条件下，完整 Brier 风险也严格更小。
    这与上一轮的不可能性不矛盾：这里 `pU ≠ pR`，噪声底本身下降了。 -/
theorem risk_dominates_of_correctness {pR pU mR mU vR vU K : ℝ}
    (hpR : 1 / 2 ≤ pR) (hpU : pU ≤ 1) (hcorrect : pR < pU)
    (hbias : calibrationBias pU mU ≤ calibrationBias pR mR)
    (hvar : vU / K ≤ vR) :
    risk pU mU (vU / K) < risk pR mR vR := by
  have h := pareto_dominates_of_correctness hpR hpU hcorrect hbias hvar
  rw [risk_eq_bias_add_totalVariance, risk_eq_bias_add_totalVariance]
  exact add_lt_add_of_le_of_lt h.1 h.2

/-- 主定理 P4：正确率优势本身不足以推出左上。
    RLCR：`pR = mR = 0.7`，校准偏差为零；
    rubric-rlcr：`pU = 0.8`，但 `mU = 0.2`。
    它的正确性方差更小，校准偏差却更大。 -/
theorem correctness_alone_is_not_enough :
    correctnessVariance (8 / 10) < correctnessVariance (7 / 10)
      ∧ calibrationBias (8 / 10) (2 / 10) > calibrationBias (7 / 10) (7 / 10) := by
  constructor
  · unfold correctnessVariance noise
    norm_num
  · unfold calibrationBias
    norm_num

/-- 主定理 P5：若两种方法都完美校准，则校准偏差轴重合，
    仍可由正确率优势得到总方差严格下降，但不能得到两轴都严格。 -/
theorem perfectly_calibrated_frontier {pR pU vR vU K : ℝ}
    (hpR : 1 / 2 ≤ pR) (hpU : pU ≤ 1) (hcorrect : pR < pU)
    (hvar : vU / K ≤ vR) :
    calibrationBias pU pU = calibrationBias pR pR
      ∧ totalVariance pU (vU / K) < totalVariance pR vR := by
  have hbias : calibrationBias pU pU = calibrationBias pR pR := by
    unfold calibrationBias
    ring
  have h := pareto_dominates_of_correctness hpR hpU hcorrect
    (le_of_eq hbias) hvar
  exact ⟨hbias, h.2⟩

/-- 主定理 P6：沿有效打分数 `K` 扫描，前沿朝左上移动。
    横轴（校准偏差）不变，纵轴（总方差）严格下降，只要单次方差非零。 -/
theorem frontier_moves_up_left {pU mU vU K L : ℝ}
    (hv : 0 < vU) (hK : 0 < K) (hKL : K < L) :
    calibrationBias pU mU = calibrationBias pU mU
      ∧ totalVariance pU (vU / L) < totalVariance pU (vU / K) := by
  refine ⟨rfl, ?_⟩
  have hdiv : vU / L < vU / K := div_lt_div_of_pos_left hv hK hKL
  unfold totalVariance
  linarith

/-- 主定理 P7：以固定 RLCR 工作点为参照，若 `vR > 0`，
    rubric-rlcr 的 `K`-前沿在足够大 `K` 处进入其左上区域。
    这里假设两个方法的单次置信度方差和校准偏差都不随 `K` 改变。
    这不是「任意 `K` 都支配」，而是「存在支配阈值」。 -/
theorem frontier_enters_up_left {pR pU mR mU vR vU : ℝ}
    (hpR : 1 / 2 ≤ pR) (hpU : pU ≤ 1) (hcorrect : pR < pU)
    (hbias : calibrationBias pU mU ≤ calibrationBias pR mR)
    (hvU : 0 < vU) (hvR : 0 < vR) :
    ∃ K : ℝ, 0 < K ∧
      calibrationBias pU mU ≤ calibrationBias pR mR
        ∧ totalVariance pU (vU / K) < totalVariance pR vR := by
  let K : ℝ := max 1 (vU / vR) + 1
  have hKpos : 0 < K := by dsimp [K]; positivity
  have hratio : vU / vR < K := by
    dsimp [K]
    have hle : vU / vR ≤ max 1 (vU / vR) := le_max_right _ _
    linarith
  have hmul : vU < K * vR := by
    have h := (div_lt_iff₀ hvR).1 hratio
    nlinarith
  have hvar : vU / K < vR := (div_lt_iff₀ hKpos).2 (by nlinarith)
  have hnoise : correctnessVariance pU < correctnessVariance pR :=
    correctnessVariance_lt_of_high_accuracy hpR hpU hcorrect
  refine ⟨K, hKpos, hbias, ?_⟩
  unfold totalVariance correctnessVariance at *
  linarith

/-- 主定理 P8：总方差严格下降的精确条件。
    平均打分的方差必须小于 RLCR 的置信度方差，加上正确率优势带来的噪声底下降。
    这是整条路线最有用的可检验不等式。 -/
theorem totalVariance_improvement_iff {pR pU vR vU K : ℝ} :
    totalVariance pU (vU / K) < totalVariance pR vR ↔
      vU / K - vR < correctnessVariance pR - correctnessVariance pU := by
  unfold totalVariance correctnessVariance
  constructor <;> intro h <;> linarith

/-- 主定理 P9：`vR = 0` 时，平均仍可能不能支配；反例中 `vU = 0.2`、`K = 2`。 -/
theorem zero_baseline_variance_counterexample :
    totalVariance (8 / 10) ((1 / 5) / 2) > totalVariance (7 / 10) 0 := by
  unfold totalVariance noise
  norm_num

/-- 主定理 P10：同一个零方差基线下，若 `K` 足够大，仍然可以支配。
    因此 P9 不是「零方差基线永远不可战胜」，只是支配阈值更高。 -/
theorem zero_baseline_variance_positive_example :
    totalVariance (8 / 10) ((1 / 5) / 100) < totalVariance (7 / 10) 0 := by
  unfold totalVariance noise
  norm_num

/-- 主定理 P11：把 P10 写成一般阈值形式。
    当 `vR = 0` 且噪声底下降量为正时，取 `K > vU / Δ` 即可。 -/
theorem zero_baseline_threshold {pR pU vU K : ℝ}
    (hvU : 0 < vU) (hK : 0 < K)
    (hΔ : 0 < correctnessVariance pR - correctnessVariance pU)
    (h : vU < K * (correctnessVariance pR - correctnessVariance pU)) :
    totalVariance pU (vU / K) < totalVariance pR 0 := by
  have hdiv : vU / K < correctnessVariance pR - correctnessVariance pU := by
    exact (div_lt_iff₀ hK).2 (by nlinarith)
  unfold totalVariance correctnessVariance at *
  linarith

end Frontier

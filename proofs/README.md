# Frontier：rubric-RLCR 定理包

本包从零重建，服务于 spec #57 的估计器层与机制层定理清单。当前内容由 ticket #58
（E2 桥引理 + 证明管线）交付；ticket #59–#64 在其上填充。包**不继承** PR #23/#55 的
任何结论，也不复活 #33 路线。

- 工具链：Lean `v4.36.0`、Mathlib `v4.36.0`（`lake-manifest.json` 固定）。
- 构建产物不入库：`/.lake`、`*.olean`、`*.ilean`、`*.ltar`、TeX 中间产物与 PDF 均已忽略。

## 模块表

| 模块 | 内容 | 层标注 |
| --- | --- | --- |
| `Frontier/Layers/Prob.lean` | 有限概率空间 `FinProb`、`E`、`Var`、`var_eq`、`mass`、`sliceSum`、`IsDetGiven`、`CondMean`、`sliceVar` | agnostic |
| `Frontier/Layers/LayerTags.lean` | 不透明 `QuestionId`/`SolveText`；`est_l2_not_determine_l1_witness` | agnostic（跨层反例） |
| `Frontier/Layers/Protocol.lean` | 协议/机制级奖励 `rewardOf` 及其化简引理 | L2（协议事实） |
| `Frontier/Bridge/RewardIdentity.lean` | E2 两条定理：`est_reward_simplify_of_valid`、`est_reward_expectation_bridge` | L2 / agnostic |
| `Frontier/Grid/Params.lean` | 网格参数（分母 20、`qNum`、`qOfNum`、`cNum`、`kOf`）与 `#eval` 基数 | agnostic（网格层） |
| `Frontier/Grid/BridgeGrid.lean` | `grid_reward_bridge`、`grid_reward_ge_half`、`grid_reward_eq_half_at_witness` 及 `_rat` 桥接推论 | agnostic（网格层） |
| `Frontier.lean` | 汇总导入（只含本票模块；#63 收口） | — |

## 定理计数

主陈述 6 条（design.md D 节 #58 清单的逐一展开；该节把网格层三项合并编号为 4–5）：

| # | 定理 | 层 |
| --- | --- | --- |
| 1 | `est_reward_simplify_of_valid` | L2 |
| 2 | `est_reward_expectation_bridge` | agnostic |
| 3 | `est_l2_not_determine_l1_witness` | agnostic |
| 4 | `grid_reward_bridge` | agnostic |
| 5 | `grid_reward_ge_half` | agnostic |
| 6 | `grid_reward_eq_half_at_witness` | agnostic |

辅助引理（单列，不计入主陈述）：

- `FinProb.E_add`、`FinProb.E_sub`、`FinProb.E_mul_left`、`FinProb.E_const`、`FinProb.E_congr`、`FinProb.E_add3`、`FinProb.var_eq`；
- `rewardOf_true`、`rewardOf_false`；
- `grid_reward_bridge_rat`、`grid_reward_ge_half_rat`、`grid_reward_eq_half_at_witness_rat`。

`var_decomp`（A 节的总方差分解）按归属留给 ticket #59（E3），本票不陈述、不留占位。

## 构建

```bash
cd proofs
lake exe cache get        # 首次；或按 .spec57-notes/BUILD-PRIMER.md 用 cp -al 预热
lake build                # 退出码 0
```

网格基数由 `Frontier/Grid/Params.lean` 的 `#eval` 打印：

```
21    -- (Finset.range 21).card
126   -- (Finset.range 21).card * 2 * 3（n ∈ Fin 21 × c ∈ Bool × K ∈ {2,4,8}）
```

## TeX

```bash
cd proofs
xelatex -interaction=nonstopmode -halt-on-error tex/main.tex
xelatex -interaction=nonstopmode -halt-on-error tex/main.tex   # 第二遍不得有 undefined reference
```

`tex/sec-e2-bridge.tex` 中每条命题的 `\label{thm:<Lean 名>}` 与 Lean 定理名一一对应。

## 公理记录

临时文件（已删除，未入库）中执行 `#print axioms`，输出如下：

```
'Frontier.est_reward_simplify_of_valid' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_reward_expectation_bridge' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_l2_not_determine_l1_witness' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_reward_bridge' depends on axioms: [propext]
'Frontier.Grid.grid_reward_ge_half' depends on axioms: [propext]
'Frontier.Grid.grid_reward_eq_half_at_witness' depends on axioms: [propext]
'Frontier.Grid.grid_reward_bridge_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_reward_ge_half_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_reward_eq_half_at_witness_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.FinProb.var_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
```

没有 `sorryAx`；网格判定只经过 kernel（`decide`）。

## 形式化边界

1. **概率模型**：有限支撑、`ℚ` 值权重，不使用测度论。所有陈述对任意有限联合分布成立，不要求独立或矩假设。
2. **协议/机制级**：格式谓词是抽象 `Bool`；奖励函数 `rewardOf` 按协议事实引用，正则/解析器不形式化。填补规则留待 ticket #61。
3. **层纪律**：本包没有任何以 L1 逐题正确率 `p` 为前提的定理；`est_l2_not_determine_l1_witness` 是跨层组合不可构造的最小证据；L2 陈述不与 L1 量并列。包内不出现 `v_U = 0` 与 `p ∈ (0,1)` 并存的命题。
4. **网格层**：所有网格命题写成整数标度（分母 800），只用 kernel `decide`；`_rat` 推论负责把整数命题翻译回 `q = k/20` 的 `ℚ` 形式并连接到 `rewardOf`。网格是反例判定与 attainment 证据，不替代全称定理。
5. **入口**：本票不新增任何 Python 测试或运行时入口；`cygnus/`、`configs/`、`scripts/` 与训练路径不受影响。

## 与其他 ticket 的接口

- #59：在本包 `FinProb` 上添加 `var_decomp` 与 E3 方差定理；可复用 `E_*` 与 `var_eq`。
- #60：E4 基线定理，使用 `FinProb.E` 的线性性。
- #61：机制层引用 `rewardOf` 与格式谓词抽象。
- #62：E5 在 `ℝ` 上另起 `noncomputable section`，只借用本包类型区分的约定。
- #63：完成 `Frontier.lean` 汇总导入、TeX 收口与本 README 定稿。

<!-- ticket-59 -->

### E3 条件层纪律与两层方差（ticket #59）

| 模块 | 内容 | 层标注 |
| --- | --- | --- |
| `Frontier/Estimator/Variance.lean` | E3 全方差分解及其组装引理；确定性切片零方差；两点/两标签切片正方差；总方差顺序的两条显式见证；条件方差有序但总方差符号未定的合取陈述 | L2（外层条件化在解题段 `Y`） |
| `Frontier/Grid/VarianceGrid.lean` | `grid_total_var_witness_A`、`grid_total_var_witness_B`、`grid_cond_var_order`、`2×2` 全方差分解与条件方差严格序的网格全量化检查、闭式与边界/最大值 attainment，及 `_rat` 桥接推论 | agnostic（网格层） |

主陈述 10 条（design.md D 节 #59 清单：`est_var_eq` 按该节列为第 1 条）：

| # | 定理 | 层 |
| --- | --- | --- |
| 1 | `est_var_eq` | agnostic |
| 2 | `est_total_variance` | L2 |
| 3 | `est_cond_var_zero_of_det` | L2 |
| 4 | `est_two_point_var_pos` | agnostic |
| 5 | `est_GR_cond_var_pos` | L2 |
| 6 | `est_total_var_order_witness` | L2 |
| 7 | `est_total_var_reverse_order_witness` | L2 |
| 8 | `est_cond_var_order_but_total_var_undetermined` | L2 |
| 9 | `grid_total_var_witness_A`、`grid_total_var_witness_B` | agnostic（网格层） |
| 10 | `grid_cond_var_order`、`grid_total_var_order_boundary_attained` | agnostic（网格层） |

覆盖主命题的网格全量化检查 2 条（`decide`，量化域 `Fin 21 × Fin 21`）：

| # | 定理 | 层 | 覆盖 |
| --- | --- | --- | --- |
| 11 | `grid_total_variance_2x2` | agnostic（网格层） | `est_total_variance`：`2×2` 空间、分支权重 `(a,20−a,b,20−b)/40`、标度 `1600`，含零质量分支边界 |
| 12 | `grid_cond_var_strict_order` | agnostic（网格层） | `est_GR_cond_var_pos`：`a ≠ b` 时两标签等权切片方差 `(a−b)^2 > 0` |

辅助引理（单列，不计入主陈述）：

- `est_E_condMean_eq`、`est_slice_deviation_eq`、`est_E_cross_eq_zero`、
  `est_second_moment_decomp`、`est_E_cond_sq_eq_sum_sliceVar`、`est_Var_condMean_eq`
  （全方差分解的组装步骤）；
- `grid_total_var_order_closed_form`、`grid_total_var_order_max_attained_rat`，以及
  `grid_total_var_witness_A_rat`、`grid_total_var_witness_B_rat`、`grid_cond_var_order_rat`、
  `grid_total_variance_2x2_rat`、`grid_cond_var_strict_order_rat`、
  `grid_total_var_order_closed_form_rat`、`grid_total_var_order_boundary_attained_rat`。

见证数值（手算 + `norm_num` 复核）：`Var(Ĝ_U) = 3/64`；见证 A 的
`Var(Ĝ_R) = 1/1600`（标签 `9/20, 1/2`，两切片条件均值同为 `19/40`）；见证 B 的
`Var(Ĝ_R) = 1/4`（标签 `0, 1`，两切片条件均值同为 `1/2`）。条件方差严格有序
（`Ĝ_U` 每个切片为零、`Ĝ_R` 每个切片为正），但总方差之差的符号未定：
`1/1600 < 3/64 < 1/4`。

`#print axioms` 输出（临时文件运行后删除）：

```
'Frontier.est_var_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_E_condMean_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_slice_deviation_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_E_cross_eq_zero' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_second_moment_decomp' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_E_cond_sq_eq_sum_sliceVar' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_Var_condMean_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_total_variance' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_cond_var_zero_of_det' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_two_point_var_pos' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_GR_cond_var_pos' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_total_var_order_witness' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_total_var_reverse_order_witness' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_cond_var_order_but_total_var_undetermined' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_total_var_witness_A' does not depend on any axioms
'Frontier.Grid.grid_total_var_witness_B' does not depend on any axioms
'Frontier.Grid.grid_cond_var_order' does not depend on any axioms
'Frontier.Grid.grid_total_variance_2x2' depends on axioms: [propext]
'Frontier.Grid.grid_cond_var_strict_order' depends on axioms: [propext]
'Frontier.Grid.grid_total_var_order_closed_form' depends on axioms: [propext]
'Frontier.Grid.grid_total_var_order_boundary_attained' does not depend on any axioms
'Frontier.Grid.grid_total_var_witness_A_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_total_var_witness_B_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_cond_var_order_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_total_variance_2x2_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_cond_var_strict_order_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_total_var_order_closed_form_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_total_var_order_boundary_attained_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_total_var_order_max_attained_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
```

没有 `sorryAx`。本节没有以 L1 逐题正确率 `p` 为前提的定理；L2 条件陈述只出现在
`Frontier/Estimator/Variance.lean`。

<!-- ticket-60 -->

### E4 基线层（ticket #60）

| 模块 | 内容 | 层标注 |
| --- | --- | --- |
| `Frontier/Estimator/Baseline.lean` | E4 缩放与 LOO 无偏；前提非空见证、含自身非无偏见证；E6 截断见证 | L3（`π_θ`，同步 `trainer_mode = sync`） |
| `Frontier/Grid/BaselineGrid.lean` | `grid_baseline_factor`、`grid_loo_factor`、`grid_tis_truncation` 及 `_rat` 桥接 | agnostic（网格层） |

主陈述 5 条（`est_*`）+ 3 条（`grid_*`）= 8 条：

| # | 定理 | 层 |
| --- | --- | --- |
| 1 | `est_self_inclusive_baseline_scaling_at_piTheta` | L3 |
| 2 | `est_loo_baseline_unbiased_at_piTheta` | L3 |
| 3 | `est_baseline_hypotheses_satisfiable_witness` | L3 |
| 4 | `est_self_inclusive_not_unbiased_witness` | L3 |
| 5 | `est_tis_truncation_differs_witness`（E6） | L3 |
| 6 | `grid_baseline_factor` | agnostic |
| 7 | `grid_loo_factor` | agnostic |
| 8 | `grid_tis_truncation`（E6 网格） | agnostic |

辅助引理：`FinProb.E_finset_sum`、`FinProb.E_univ_sum`、`uniform22`、`Xw`、`Dw`，
以及 `grid_baseline_factor_rat`、`grid_loo_factor_rat`、`grid_tis_truncation_rat`。

前提口径：`hdiag`/`hscore`/`hcross` 是「给定题目时组内 rollout 独立 + score 均值为零」
的代数后果；乘积测度构造不在 Lean 中形式化，定理不声称从独立性推出它们。
所有无偏陈述带 `π_θ` 下标与同步训练默认；E6 表明截断后的估计器不同于理想估计器。

<!-- ticket-61 -->

## 机制层：M1–M4（ticket #61）

全部命题标注为**协议/机制级**（protocol/mechanism level）：格式谓词、解析规则与重问
填补流程按协议事实引用，不形式化正则表达式、解析器或 math-verify 判定。新增模块：

| 模块 | 内容 | 层标注 |
| --- | --- | --- |
| `Frontier/Mechanism/Reward.lean` | M1：`mech_reward_ge_half_of_format_valid`、`mech_reward_eq_zero_of_format_invalid`；M2：递归填补 `impute`（`imputeSum`/`imputeCount`）与 `impute_nil`、`impute_cons`、`impute_pair`、`imputeSum_bounds`、`mech_impute_mem_unit`、`mech_imputed_reward_ge_half`、`mech_rlcr_missing_label_reward_zero`；M3：`solveFits`/`solveFitsRubric`、`rlcrReward`/`rubricReward` 与 `mech_capacity_nonempty`、`mech_capacity_rlcr_truncated`、`mech_capacity_rubric_ge_half`、`mech_capacity_gap`、`mech_capacity_sensitivity` | L2 / agnostic（协议/机制级） |
| `Frontier/Mechanism/NonImplication.lean` | M4：`mech_not_imply_brier_witness`、`mech_not_imply_ece_witness`、`mech_not_imply_accuracy_witness`；辅助 `brierTerm`、`eceProxy` | L2（协议/机制级） |
| `Frontier/Grid/MechanismGrid.lean` | `grid_mech_reward_ge_half`、`grid_format_invalid_zero`、`grid_capacity_domain`、`grid_capacity_sensitivity`、`grid_mech_impute`，各配 `_rat` 桥接 | agnostic（网格层） |

主陈述 18 条（机制层 13 + 网格层 5）：

| # | 定理 | 层 |
| --- | --- | --- |
| 1 | `mech_reward_ge_half_of_format_valid` | L2 |
| 2 | `mech_reward_eq_zero_of_format_invalid` | L2 |
| 3 | `mech_impute_mem_unit` | L2 |
| 4 | `mech_imputed_reward_ge_half` | L2 |
| 5 | `mech_rlcr_missing_label_reward_zero` | L2 |
| 6 | `mech_capacity_nonempty` | L2 |
| 7 | `mech_capacity_rlcr_truncated` | L2 |
| 8 | `mech_capacity_rubric_ge_half` | L2 |
| 9 | `mech_capacity_gap` | L2 |
| 10 | `mech_capacity_sensitivity` | agnostic |
| 11 | `mech_not_imply_brier_witness` | L2 |
| 12 | `mech_not_imply_ece_witness` | L2 |
| 13 | `mech_not_imply_accuracy_witness` | L2 |
| 14 | `grid_mech_reward_ge_half` | agnostic |
| 15 | `grid_format_invalid_zero` | agnostic |
| 16 | `grid_capacity_domain` | agnostic |
| 17 | `grid_capacity_sensitivity` | agnostic |
| 18 | `grid_mech_impute` | agnostic |

M4 的显式数值见证（定理只陈述数值关系，不构成「方法优于」的结论）：

- Brier：配置 A（全部正确、置信度 `1/2`）期望奖励 `11/8 = 1.375`、Brier 项 `1/4`；
  配置 B（半对半错、置信度 `1`/`0`）期望奖励 `5/4 = 1.25`、Brier 项 `0`。
- 单桶校准代理 `|E Q - E C|`：配置 A 期望奖励 `11/8`、代理 `1/2`；配置 B（置信度恒
  `1/2`、半对半错）期望奖励 `9/8 = 1.125`、代理 `0`。
- 准确率：配置 A（`99/100` 正确且置信度 `1`、`1/100` 错误且置信度 `0`）期望奖励
  `299/200 = 1.495`、准确率 `99/100`；配置 B（全部正确、置信度 `1/2`）期望奖励
  `11/8 = 1.375`、准确率 `1`。

形式化边界（本票新增部分）：格式谓词为抽象布尔值，正则与解析器不形式化；正确性指示
`c` 是协议输入，math-verify 判定不形式化；容量截断只在 `rlcrReward`/`rubricReward`
定义层面陈述；重问触发与有效值来源是协议事实，Lean 只验证均值填补（空组 `1/2`）的
区间性质；M4 的校准代理是单桶间隙，等宽 ECE 分桶在 Python 侧完成，不作结论。

网格层把奖励乘以 `800`、容量域取 `L = 40`、`t = 1`，只用 kernel `decide`；网格显式
覆盖边界点 `ℓ = 39 = L - t`（两容量均成立）与 `ℓ = 40`（rubric 成立、RLCR 截断）。

公理记录（`#print axioms` 实际输出）：机制层 13 条与网格 `_rat` 桥接均依赖
`[propext, Classical.choice, Quot.sound]` 的子集；`grid_mech_reward_ge_half`、
`grid_format_invalid_zero` 依赖 `[propext]`；`grid_capacity_domain`、
`grid_capacity_sensitivity`、`grid_mech_impute` 不依赖任何公理。没有 `sorryAx`。

`tex/sec-mechanism.tex` 与本节一一对应（标签 `thm:<Lean 名>`）。

<!-- ticket-62 -->

### E5 直接依赖项与翻牌面结构（ticket #62）

| 模块 | 内容 | 层标注 |
| --- | --- | --- |
| `Frontier/Estimator/Direct.lean` | 直接依赖项 `∂R/∂q = c − q` 及其在单位方格上的界；沿参数路径的链式法则；局部常值 ⇒ 导数为零；翻牌面 `EventuallyConstantOutside` 与「翻牌外直接项为零」；两步显式反例/见证（零条件方差不蕴含参数无关、典型点直接项非零）；单翻牌步函数的支撑定理 | L2（解析侧 `ℝ`，与 `ℚ` 概率层只在陈述层拼接） |
| `Frontier/Grid/DirectGrid.lean` | 直接项界 `20c − n ∈ [−20, 20]`；步长 `h = 1/20` 的单翻牌步函数有限差商（翻牌处 `20`、其余 `0`）及两条 `_rat` 桥接 | agnostic（网格层） |

主陈述 10 条（design.md D 节 #62 清单 9 条，其中第 3、4 项各含辅助引理；
`est_direct_supported_on_flips` 为 ticket #62 正文允诺的「若可行」结构定理，已落地）：

| # | 定理 | 层 |
| --- | --- | --- |
| 1 | `est_reward_deriv_q`（伴随 `est_reward_hasDerivAt`） | L2 |
| 2 | `est_reward_deriv_q_mem_Icc` | L2 |
| 3 | `est_reward_chain_rule` | L2 |
| 4 | `est_deriv_zero_of_locally_const` | agnostic |
| 5 | `est_direct_terms_vanishing_off_flips`（定义 `EventuallyConstantOutside`） | L2 |
| 6 | `est_var_zero_not_imply_param_indep_witness` | L2（见证，跨域拼接） |
| 7 | `est_direct_term_nonzero_witness` | L2（见证） |
| 8 | `est_direct_supported_on_flips` | L2 |
| 9 | `grid_deriv_bound`（伴随 `grid_deriv_bound_rat`） | agnostic（网格层） |
| 10 | `grid_direct_term_difference_quotient`（伴随 `grid_direct_term_difference_quotient_rat`） | agnostic（网格层） |

辅助引理（单列，不计入主陈述）：`est_reward_hasDerivAt`；网格定义 `flipScore`；
`grid_deriv_bound_rat`、`grid_direct_term_difference_quotient_rat`。

两域拼接：概率层 `Frontier.Layers.Prob` 是有限、`ℚ` 值的；`Direct.lean` 的导数层是
`ℝ` 上的解析陈述。两域只在陈述层拼接——greedy 打分对每个解题段是一个 `ℚ` 值（E3 的
零条件方差），本节研究这个值随实参数 `θ` 的运动。没有任何 Lean 定理跨域连接一个
`ℚ` 方差与一个 `ℝ` 导数。

**贪心翻牌率代理（可测定义，不是 Lean 定理，供 ticket #64 的可测性表逐行引用）。**
给定相邻两个 checkpoint（记为 `prev` 与 `next`），按配对键
`(question_hash, rollout_index)` 对齐两边的逐样本贪心置信度，记配对集合为 `Pairs`，
其中 `q_prev(p)`、`q_next(p)` 为配对 `p` 在两边的贪心置信度。翻牌率代理定义为
\[
  \text{flipRate} \;=\; \frac{\#\{\,p \in Pairs : q_{prev}(p) \neq q_{next}(p)\,\}}{\#Pairs}.
\]
即相邻 checkpoint 上按 `(question_hash, rollout_index)` 配对的贪心置信度变化比例。
它的可测性依赖配对键的稳定性与逐样本产物的保存；当前训练协议只保存聚合诊断，
因此 #64 表中该行状态为「证据不足：需 per-sample 配对产物」。本节不为代理陈述任何
定理，也没有定理声称网格差商等于该代理。

形式化边界（本票新增部分）：Lean 证明的是直接项存在（`est_reward_deriv_q`）、在单位
方格上有界（`est_reward_deriv_q_mem_Icc`）、经由参数路径的链式法则
（`est_reward_chain_rule`）、分段常值处为零并支撑于翻牌面
（`est_direct_terms_vanishing_off_flips`、`est_direct_supported_on_flips`）、以及在典型点
非零（`est_direct_term_nonzero_witness`）。「score-function 不覆盖直接项」是对估计器定义
的论证（ADR-0001 的取舍）：直接项 `(c − q)·dq/dθ` 不含 score（对数导数）因子，故不被
score 项吸收；这是陈述/实现层面的解释，**不是** Lean 定理，本包不形式化策略梯度估计器。
翻牌率代理是数据侧的可测定义，不是定理；网格差商只是它在朴素单翻牌步函数上的离散
实例（`grid_direct_term_difference_quotient`），不声称等于真实翻牌率。网格层量化域为
`Fin 21`（界）与 `Fin 20`（差商），只用 kernel `decide`；网格命题非平凡性由换名/换参
检验说明：把 `flipScore` 换成常值、改变翻转点或跳变幅度，`grid_direct_term_difference_quotient`
即不成立；`grid_deriv_bound` 在 `c = 0, n = 20` 与 `c = 1, n = 0` 处取到边界。

### E5 `#print axioms` 输出（临时文件运行后删除）

```
'Frontier.est_reward_hasDerivAt' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_reward_deriv_q' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_reward_deriv_q_mem_Icc' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_reward_chain_rule' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_deriv_zero_of_locally_const' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_direct_terms_vanishing_off_flips' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_var_zero_not_imply_param_indep_witness' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_direct_term_nonzero_witness' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_direct_supported_on_flips' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_deriv_bound' does not depend on any axioms
'Frontier.Grid.grid_direct_term_difference_quotient' does not depend on any axioms
'Frontier.Grid.grid_deriv_bound_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_direct_term_difference_quotient_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
```

`tex/sec-e5-direct.tex` 与本节一一对应（标签 `thm:<Lean 名>`）。

<!-- ticket-63 -->

（待 ticket #63 填充：汇总导入、TeX 收口、换名检验与最终定理 → 层总表。）

<!-- ticket-64 -->

### 可测性表与证据边界（ticket #64）

完整表见 [`docs/research/spec57-measurability.md`](docs/research/spec57-measurability.md)。
固定 revision `d035c9cd46eee7af111c52914510a95e386aa104`、运行
`rubric-rlcr-20261209-051727-d035c9c`：共 10 行，有值 4 行（解析失败率、重问成功率、
平均置信度、置信度分桶直方图），证据不足 5 行（`Var(q|y)`、贪心翻牌率代理、
ties/跨 outcome tie 对、不同取值数/众数占比、复算完整性），不适用 1 行
（`trainer_mode: sync` 下的 ESS 与 IS 权重分位）。证据不足行不进入任何结论句；
T10 报告的 45.17% 等训练 batch 数字只作二手记录。

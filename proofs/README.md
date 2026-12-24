# Frontier：rubric-RLCR 估计器与机制层定理包

本包是 spec #57 的可核验交付物，由 tickets #58–#63 增量建成，并由 ticket #126 增加 T1 信息状态见证、ticket #127 增加 T2 联合策略桥梁、ticket #128 增加 T3 奖励形状对照、ticket #129 增加 T4 冻结 rollout 估计器对照、ticket #130 增加 T5 有限策略优化定理；本次论文解读增加 T6 静态准确率审计；#142/#148 增加 rubric-rlcr-st 分段训练代数审计。它把 rubric-rlcr
相对 RLCR 在**估计器层**（单步策略梯度估计器的条件方差、基线与直接依赖项）与
**机制层**（协议奖励、解析失败填补、容量域）能正面陈述的命题写成 Lean 定理，并对
「证不到」的部分给出显式边界。

- 工具链：Lean `v4.36.0`、Mathlib `v4.36.0`（`lake-manifest.json` 固定）。
- 构建产物不入库：`/.lake`、`*.olean`、`*.ilean`、`*.ltar`、TeX 中间产物与 PDF
  均已由 `proofs/.gitignore` 忽略。
- **本包不继承 PR #23/#55 的任何结论，不复活 #33 的测度论路线**；详见文末声明。

## 模块表

`Frontier.lean` 是汇总导入，import 全部 31 个叶子模块；`lakefile.toml` 的
`globs = ["Frontier", "Frontier.+"]` 与 `defaultTargets = ["Frontier"]` 保证
`lake build` 既编译汇总文件本身、也编译整个 glob（只写 `"Frontier.+"` 时 Lake 不编译
根模块，`Frontier.lean` 的 import 错误会被漏掉；本票已修正）。

import 方向为 `Layers` ← `Bridge|Estimator|Mechanism` ← `Grid`，无环；`Layers/Prob`、
`Layers/Protocol` 与 `Grid/Params` 直接 import `Mathlib`。审计模块复用包内层模块：
`Audit/InformationState` 依赖 `Layers/Prob`、`Layers/Protocol` 与 `Estimator/Variance`；
`Audit/JointPolicy` 依赖 `Audit/InformationState`；`Audit/RewardComparison` 依赖
`Layers/Protocol`；`Audit/EstimatorComparison` 依赖 `Estimator/Baseline`、
`Estimator/Variance` 与 `Audit/InformationState`。`Audit/PolicyOptimization` 是 T5 有限策略
更新模块，直接 import `Mathlib`，不依赖包内其他模块；`Audit/PaperAccuracy` 是 T6 论文准确率审计，直接 import `Mathlib`，不依赖包内其他模块。网格层对主证明模块与审计模块有依赖，
这是 `_rat` 桥接与网格见证所必需的：`Grid/BridgeGrid → Bridge/RewardIdentity`（把整数奖励
桥接回 `rewardOf` 与 `1 + cq − q²/2`），`Grid/MechanismGrid → Mechanism/Reward`（把网格
奖励界接到 M1、`impute` 与 `solveFits`），`Grid/InformationStateGrid → Audit/InformationState`，
`Grid/EstimatorComparisonGrid → Audit/EstimatorComparison`；`Grid/JointPolicyGrid` 与
`Grid/RewardComparisonGrid` 直接依赖 `Layers/Protocol`，不使用包内其他层模块。`Grid/MechanismGrid`
还 import `Grid/BridgeGrid`，以便把 M1 的网格命题 `grid_mech_reward_ge_half` 写成
`grid_reward_ge_half` 的公开别名，不再重复证明同一陈述。不存在反向 import（主证明模块与
审计层不 import 网格层）。

| 模块 | 内容 | 层标注 | 定理声明数 |
| --- | --- | --- | ---: |
| `Frontier/Layers/Prob.lean` | 有限概率空间 `FinProb`、`E`、`Var`、`var_eq`、`mass`、`sliceSum`、`IsDetGiven`（**L2 层符号**）、`CondMean`、`sliceVar` | agnostic（`IsDetGiven` 定义 L2） | 7 |
| `Frontier/Layers/LayerTags.lean` | L1 层符号 `L1Rate`、L3 组索引 `GroupIndex K = Fin K`；跨层非确定见证 `est_l2_not_determine_l1_witness`（结论用 `L1Rate`） | L1/L3（见证 agnostic） | 1 |
| `Frontier/Layers/Protocol.lean` | 协议/机制级奖励 `rewardOf` 及 `rewardOf_true`/`rewardOf_false` | L2（协议事实） | 2 |
| `Frontier/Bridge/RewardIdentity.lean` | E2：`est_reward_simplify_of_valid`、`est_reward_expectation_bridge` | L2 / agnostic | 2 |
| `Frontier/Estimator/Variance.lean` | E3：全方差分解、确定性切片零方差、两标签正方差 `est_label_arm_cond_var_pos`、总方差顺序两向见证、条件方差有序而总方差未定 | L2（外层条件化在 `Y`） | 14 |
| `Frontier/Estimator/Baseline.lean` | E4：含自身基线缩放、LOO 无偏、常数基线 `est_constant_baseline_at_piTheta`、前提可满足见证、含自身非无偏见证；E6 截断见证 | L3（`π_θ`，同步） | 12 |
| `Frontier/Estimator/Direct.lean` | E5：`∂R/∂q = c − q`、单位方格界、链式法则、局部常值、翻牌面支撑、两域拼接见证 | L2（解析侧 `ℝ`） | 9 |
| `Frontier/Mechanism/Reward.lean` | M1–M3：格式有效下界/无效归零、重问填补、RLCR 缺标签归零、容量域与敏感性 | L2（协议/机制级） | 14 |
| `Frontier/Mechanism/NonImplication.lean` | M4：不蕴含 Brier / 校准代理 / 准确率优势的三条数值反例 | L2（协议/机制级） | 3 |
| `Frontier/Mechanism/BayesAct.lean` | L1：论文形状的 Bayes act `q* = p`——期望奖励、闭式、增益恒等式 `E(p,p) − E(p,q) = (q−p)²/2`，最大值与严格性 | L2（协议事实） | 4 |
| `Frontier/Mechanism/Bimodal.lean` | L3/L4：置信门端点与严格递增、四角精确值及严格降序、分支象限单调、做对溢价闭式与危害区边界存在唯一；双峰低下界（`1/20`）单列；M4 双峰对照见证 | L2（解析侧 `ℝ`） | 33 |
| `Frontier/Mechanism/BimodalBayesAct.lean` | L2：门值期望的仿射式、端点最优（`≤ max`，不做区间内极大值断言）、`q = 1` 最优当且仅当 `p > p* = 25/41`、任意 `θ ∈ (0,1)`/`τ > 0` 下最优与阈值不随 `θ, τ` 改变（「平滑不改变最优」）、参数化双峰族的 `p* + s* = 1` 双向条件（当且仅当两峰等高）；数值实例 `p* = 25/41 ≈ 0.6098`、`s* = 12/41 ≈ 0.2927`、`p* + s* = 37/41 ≈ 0.9024` | L2（协议事实，解析侧 `ℝ`） | 31 |
| `Frontier/Mechanism/RewardIdentityFailure.lean` | L5：双峰形状下 `E[reward] = 1 + (E[C] − Brier)/2` 的两个数值失效见证（完美硬判定 `7/5` vs `5/4`；过度自信 `31/40` vs `1`）、存在性、同配置下论文形状满足恒等式的对照 | L2（见证）/ agnostic（对照） | 13 |
| `Frontier/Grid/Params.lean` | 网格参数（分母 20、`qNum`、`qOfNum`、`cNum`、`kOf`、标度 `rewardScale = 800`、`halfScale = 400`）与 `#eval` 基数 | agnostic（网格层） | 0 |
| `Frontier/Grid/BridgeGrid.lean` | E2 网格：`grid_reward_bridge`、`grid_reward_ge_half`、`grid_reward_eq_half_at_witness` 及 `_rat` 桥接 | agnostic（网格层） | 6 |
| `Frontier/Grid/VarianceGrid.lean` | E3 网格：两条方差见证的交叉相乘、`2×2` 全方差分解、条件方差严格序、闭式与边界/最大值 attainment 及 `_rat` 桥接 | agnostic（网格层） | 15 |
| `Frontier/Grid/BaselineGrid.lean` | E4/E6 网格：`grid_baseline_factor`、`grid_loo_factor`、`grid_tis_truncation` 及 `_rat` 桥接 | agnostic（网格层） | 6 |
| `Frontier/Grid/MechanismGrid.lean` | M1–M3 网格：奖励下界（`grid_mech_reward_ge_half` 为 `grid_reward_ge_half` 别名）、双侧间距 `grid_format_valid_invalid_gap`、无效归零、容量域/边界/敏感性、空组填补边界、两值填补及 `_rat` 桥接 | agnostic（网格层） | 15 |
| `Frontier/Grid/DirectGrid.lean` | E5 网格：直接项界 `20c − n ∈ [−20,20]`、单翻牌步函数差商及 `_rat` 桥接 | agnostic（网格层） | 4 |
| `Frontier/Audit/InformationState.lean` | T1（#126）：条件 Brier 风险分解 `E[(q(Y)−C)²] = E[(q(Y)−E[C|Y])²] + ∑_y sliceVar`、确定性 verifier 条件风险为零、论文代码奖励条件分解、边际校准不蕴含条件校准的有限反例 | agnostic / L2（条件化在解题段 `Y`） | 4 |
| `Frontier/Grid/InformationStateGrid.lean` | T1（#126）网格：标度 `288` 的确定性 verifier、随机潜在正确性 properness、边际校准非条件校准三个 kernel `decide` 见证及 `_rat` 桥接 | agnostic（网格层） | 6 |
| `Frontier/Audit/JointPolicy.lean` | T2（#127）：有限条件均值期望、Bayes 二阶矩与方差/正确率恒等式、确定性 verifier 下 Bayes value 等于正确率及两个候选联合策略的排序保持 | L2（条件化在解题段 `Y`） | 5 |
| `Frontier/Grid/JointPolicyGrid.lean` | T2（#127）网格：随机潜在正确性的严格正确率倒排见证与确定性 verifier 边际—条件差距见证 | agnostic（网格层） | 2 |
| `Frontier/Audit/RewardComparison.lean` | T3（#128）：任意正额外 Brier 权重的静态低正确率单调性反转及 `w=1` 精确见证 | agnostic / 解析侧 `ℚ` | 2 |
| `Frontier/Grid/RewardComparisonGrid.lean` | T3（#128）网格：额外 Brier 权重改变静态联合排序并保留严格正确率倒排的 kernel `decide` 见证 | agnostic（网格层） | 1 |
| `Frontier/Audit/EstimatorComparison.lean` | T4（#129）：复用 self-inclusive 缩放与 LOO 无偏为引理；新增朴素 `K/(K-1)` 基线尺度补偿系数 `(K-2)/(K-1)`、加权 baseline 无偏条件 `E[b·D̄]=0` 及其推论、Rao–Blackwell 方差下降恒等式与不增性、零方差组零梯度见证 | L2/L3（条件化在解题段 `Y`） | 8 |
| `Frontier/Grid/EstimatorComparisonGrid.lean` | T4（#129）网格：冻结 `K=2` 策略的基线矩、尺度补偿零信号、SNR² 同一性 `25/28`、Rao–Blackwell 条件方差占比 `1/5`、加权无偏条件 `41/256`、零方差组见证及 `_rat` 桥接 | agnostic（网格层） | 10 |
| `Frontier/Audit/PolicyOptimization.lean` | T5（#130）：有限策略更新质量保持与非负、精确一步目标增益、未裁剪增益、非负/严格增益、恒定奖励零梯度与零梯度驻点 | L3（`ℚ` 有限策略） | 9 |
| `Frontier/Audit/PaperAccuracy.lean` | T6：论文 Eq. 8 期望奖励分解、校准唯一最大、校准 RLCR/RLVR 共同最优与最优准确率相同、未校准倒排见证 | L2（静态有限候选族，`ℚ`） | 6 |
| `Frontier/Audit/PromptComparison.lean` | ST（#142/#145）：共享 outcome 配对、有效解析计数、长度分位数索引有界、格式/校准退化复评阈值析取；词法代理不等同语义结论 | L3（有限报告代数） | 7 |
| `Frontier/Audit/SegmentTraining.lean` | ST（#142/#148）：独立组均值中心化总和为零、无效打分行保留奖励但零 token 贡献、主臂联合有效-token token-mean、共享分母的 micro-batch 求和不变性、DP 均方缩放与不相交梯度支持的平方和、全无效组零分子零分母、具体数值与混组反例 | L3（有限有理数代数） | 12 |
| `Frontier.lean` | 汇总导入（31 个叶子模块，无新增断言） | — | 0 |
| **合计** | | | **263** |

每行定理声明数、分类计数与 TeX 标签一致性由确定性检查核对（无需 Lean 构建）：

```bash
uv run python scripts/validate.py --scope full --check proof-docs
```

辅助引理分类的唯一机器可读来源是 `proofs/theorem-classification.json`；检查从当前
`Frontier/**/*.lean` 重新统计定理声明，按「名字以 `_rat` 结尾 → `_rat` 桥接推论；
在分类名单中 → 辅助引理；其余 → 主陈述」归类，并与本 README 的模块表、分类表、
辅助引理名单、TeX 条目数与标签逐一比对。临时增删定理而不更新本文件会使该检查失败。

## 定理计数

定理声明共 **263** 条，分三类，**互不重叠**（合计 174 + 30 + 59 = 263）：

| 类别 | 计数 | 判定方式 |
| --- | ---: | --- |
| 主陈述 | **174** | 下面显式名单之外、且不以 `_rat` 结尾的定理 |
| `_rat` 桥接推论 | **30** | 名字以 `_rat` 结尾 |
| 辅助引理 | **59** | 下面显式名单 |

复算命令：

```bash
cd proofs
grep -rhE '^(@\[[^]]*\] )?theorem ' Frontier --include='*.lean' | wc -l                    # 263
grep -rhE '^(@\[[^]]*\] )?theorem [A-Za-z0-9_]+_rat\b' Frontier --include='*.lean' | wc -l  # 30
```

辅助引理 **59** 条的精确名单（按模块）：

- `Layers/Prob`（7）：`E_add`、`E_sub`、`E_mul_left`、`E_const`、`E_congr`、`E_add3`、`var_eq`；
- `Estimator/Baseline`（6）：`E_finset_sum`、`E_univ_sum`、`uniform22_diag`、`uniform22_score`、
  `uniform22_cross`、`uniform22_self_inclusive`；
- `Layers/Protocol`（2）：`rewardOf_true`、`rewardOf_false`；
- `Mechanism/Reward`（4）：`impute_nil`、`impute_cons`、`impute_pair`、`imputeSum_bounds`；
- `Estimator/Variance`（7）：`est_var_eq`、`est_E_condMean_eq`、`est_slice_deviation_eq`、
  `est_E_cross_eq_zero`、`est_second_moment_decomp`、`est_E_cond_sq_eq_sum_sliceVar`、
  `est_Var_condMean_eq`；
- `Estimator/Direct`（1）：`est_reward_hasDerivAt`；
- `Mechanism/BayesAct`（2）：`expectedReward_closed_form`、`expectedReward_sub_self`；
- `Mechanism/Bimodal`（12）：`sigma_eq_sigmoid`、`sigma_pos`、`sigma_lt_one`、`sigma_strictMono`、
  `sigma_injective`、`continuous_sigma`、`gate_denom_pos`、`continuous_gate`、`gate_mem_unit`、
  `bimodalRewardOf_correct`、`bimodalRewardOf_incorrect`、`bimodal_premium_boundary_closed_form`；
- `Mechanism/BimodalBayesAct`（14）：`expectedBimodalReward_eq`、`expectedBimodalOfS_affine`、
  `expectedBimodalOfS_eq_combination`、`expectedBimodalOfS_one_sub_zero`、
  `bimodalRewardOfPeaks_correct`、`bimodalRewardOfPeaks_incorrect`、`bimodalRewardOfPeaks_one_one`、
  `bimodalRewardOfPeaks_zero_zero`、`bimodalRewardOfPeaks_zero_one`、`bimodalRewardOfPeaks_one_zero`、
  `bimodalRewardOfPeaks_config`、`bimodalRewardOfPeaks_premium`、`peakDecisionThreshold_config`、
  `peakGateThreshold_config`；
- `Mechanism/RewardIdentityFailure`（2）：`E_cast_real`、`brierScore_eq_cast`；
- `Audit/SegmentTraining`（1）：`segment_centered_sum`；
- `Audit/PromptComparison`（1）：`prompt_quantile_index_lt`。

`est_reward_hasDerivAt` **只**归入辅助引理这一类：它是 `est_reward_deriv_q` 的导数构造，
不是主陈述（虽然它在 TeX 中有条目）。主陈述 174 条按 ticket 分布：

- #58 六条：E2 两条 + 跨层见证一条 + E2 网格三条；
- #59 十四条：E3 全称七条 + E3 网格七条；
- #60 九条：E4 六条（含新增常数基线）+ E4/E6 网格三条；
- #61 二十一条：机制层十三条 + 机制网格八条（含新增三条）；
- #62 十条：E5 八条 + E5 网格两条；
- #95 二十一条：L3 八条（门端点精确两条、严格递增一条、四角精确四条、严格降序一条）+ 分支象限单调两条 + L4 八条（溢价闭式两条、边界取值一条、边界负值一条、零点当且仅当一条、门值边界唯一一条、任意 `θ, τ` 下门值唯一一条、危害区 confidence 唯一一条）+ 低下界一条 + M4 对照两条。`bimodal_premium_boundary_closed_form`（`s* = 12/41` 的算术闭式）归入辅助引理，不在 L4 主陈述内，以免同一名字同时出现在两类名单里；
- #93 两条：L1 论文形状 Bayes act 的最大值（`mech_bayes_act_paper_le`）与严格性
  （`mech_bayes_act_paper_lt`）；
- #99 十七条：L2 端点最优两条（门值版与门组合版）、判定阈值 `q=1` 最优当且仅当 `p > 25/41`
  两条（门值版与任意 `θ, τ` 版）、阈值上下两侧的端点最优各一条、`p* + s* = 1` 的双向条件两条
  （参数化族与出厂实例）、`p* + s* ≠ 1` 一条、参数化族在 `s*` 处两分支相等一条、数值实例
  六条（`25/41`、`12/41`、`37/41` 及其小数区间）、复用 T5 边界结果一条；
- #100 十一条：L5 论文形状恒等式的 `ℝ` 层对照 `paperExpectation_eq_bridge` 一条；见证 A
  五条（两角精确值、期望 `7/5`、恒等式值 `5/4`、不相等）；存在性一条；同一配置下论文
  形状满足恒等式一条；见证 B 三条（期望 `31/40`、恒等式值 `1`、不相等）；
- #63/#64：零条 Lean；
- #126（T1）七条：信息状态审计四条（条件 Brier 分解、确定性 verifier 零条件风险、论文代码奖励条件分解、边际校准不蕴含条件校准反例）+ T1 网格三条；
- #129（T4）十四条：估计器审计八条（其中两条是现有 Frontier 定理的公开别名）+ T4 网格六条；
- #127（T2）七条：联合策略审计五条 + T2 网格两条；
- #128（T3）三条：奖励形状审计两条 + T3 网格一条；
- #130（T5）九条：有限策略更新定理九条；
- 本次论文准确率分析（T6）六条：期望奖励恒等式、校准唯一最大、校准值、共同最优、最优准确率相同与未校准倒排见证。
- #142/#148（ST）十一条主陈述加一条辅助引理：分段训练代数模块共十二条；新增两条只限定 DP 均方口径与不相交支持，不证明 FSDP 通信实现。
- #142/#145（提示对照）六条主陈述加一条辅助引理：只证明共享 outcome、计数分区、长度索引与复评规则，不证明提示效果。

设计文档 D 节的编号把若干成对定理合并计数，故其「44 条」与这里的逐声明计数不同；
本 README 以实际 `grep -c` 为准。

TeX 文稿有 **84** 个编号条目（76 个 `theorem` + 7 个 `lemma` + 1 个 `proposition`），
标签 `thm:<Lean 名>` 与 Lean 定理名一一对应：spec #57 的 60 条主陈述全部带标签，
T1–T5 新增定理均未加入 TeX，T6 六条已加入 `sec-paper-accuracy.tex`；下面 84 条标签覆盖 #126 之前的文稿与 T6。另有 8 条辅助引理
（E3 分解 7 条 + `est_reward_hasDerivAt`）与 10 条 `_rat` 推论在文稿中展开陈述。
标签一致性由 `uv run python scripts/validate.py --scope full --check proof-docs` 确定性核对：
每个 `\label{thm:X}` 的 `X` 必须是 Lean 定理名，无重复、无孤立标签，且 `\ref{thm:X}` 均指向
已有标签；实际结果：84 个标签全部命中。

## 构建

```bash
cd proofs
mkdir -p .lake
# 首次：预热 Mathlib olean（硬链接共享）；或直接 lake exe cache get
cp -al <主 worktree>/proofs/.lake/packages .lake/packages
lake build
```

预热说明（内联）：`.lake/packages` 只存依赖包，可在多个
worktree 间用 `cp -al` 硬链接共享，避免重复下载/编译 Mathlib；`lake-manifest.json` 固定
的 rev 必须一致。本机首次预热后全量构建约 2–3 分钟。禁止 `lake update`（会改 manifest
rev）；禁止 `native_decide`。

`lake build` 退出码 0；32 个 `.olean`（31 个叶子模块 + 汇总模块）均生成于
`.lake/build/lib/lean/` 下（`find .lake/build/lib/lean -name '*.olean' | wc -l` = 32）。
构建日志只保留 Mathlib 模块系统提示，不影响证明。Lake 的构建 job 数随依赖与模块变化，
不在本文档手工维护；需要时以 `lake build` 的实际输出为准。

## TeX 编译

```bash
cd proofs
xelatex -interaction=nonstopmode -halt-on-error tex/main.tex
xelatex -interaction=nonstopmode -halt-on-error tex/main.tex   # 第二遍
```

以下记录是 T4 之前的 TeX 构建；T4/T5 未改 TeX，未宣称其文稿已经覆盖新定理。T6 已加入 TeX，当前构建结果单独记录于验证环境，不沿用旧的页数声明。两遍均退出码 0（标签稳定后已重跑至无 `Rerun` 提示）；`main.log` 中
`grep -c undefined` 为 0；输出 **26 页**。`main.tex` 依次 `\input` 七个分节：
e2/e3/e4/mechanism/e5/paper-accuracy/scope。每条命题在标题中标注 Lean 名，
`\label{thm:<Lean 名>}` 与之一一对应。

## 网格 = 整数标度

`decide` 在 `ℚ` 上不化简（实测于 probe2），因此网格层把所有格点写成**缩放整数**
命题，只用 kernel 的 `decide`（不用 `native_decide`）：

- 格点：`q = n/20`（`n : Fin 21`，覆盖 `q = 0` 与 `q = 1`）；`c ∈ {false, true}`；
  `K ∈ {2,4,8}`（`kOf`）。
- 标度集中在 `Grid/Params.lean`：`rewardScale = 800`（奖励类命题的 lcm 分母）与
  `halfScale = 400`（奖励下限 `1/2` 的整数形式），各 grid 文件用它们替代裸字面量；
  `2×2` 方差分解乘 `1600`；直接项界乘 `20`；差商步长 `h = 1/20`；T1 信息状态见证（#126）用 `t1Scale = 288` 同时清除 Brier 分母 `72` 与论文奖励分母。
- 基数：`#eval` 输出 `21`（`Finset.range 21`）与 `126`（`21 × 2 × 3`，含 `K` 尺度）。
- 角色：网格是**反例判定与 attainment 证据**，不替代主模块的全称定理；每条网格
  命题另有 `_rat` 推论把它翻译回 `ℚ` 并连接到协议函数。`grid_format_invalid_zero`
  是定义展开（`if false then X else 0 = 0`），只作协议锚点，不计入非平凡网格判定；
  非平凡的双侧检查是 `grid_format_valid_invalid_gap`。

## 直接依赖项的翻牌率代理（可测定义，非 Lean 定理）

<!-- ticket-62 -->

相邻两个 checkpoint 上，对共同的 `(question_hash, rollout_index)` 配对集合 `Pairs`
逐对比较贪心置信度 `q_prev(p)` 与 `q_next(p)`：

```text
flipRate = #{ p ∈ Pairs : q_prev(p) ≠ q_next(p) } / #Pairs
```

- 配对键 `(question_hash, rollout_index)`：`rollout_index` 是同一题内 rollout 的稳定序号。
- `q` 指贪心打分（打分段 `temperature = 0.0`、每条 rollout 一次打分）得到的置信度。
- 只有两个 checkpoint 上都存在的对才进入 `Pairs`；不配对的对不计入分母。
- 该定义是 E5 直接依赖项 `E[(c−q)·dq/dθ]` 的可测代理，量的是贪心解码下 `q` 关于参数的
  分段常值结构的翻牌比例。

**它不是 Lean 定理**：包内没有任何命题把该比例与网格差商
`grid_direct_term_difference_quotient` 或真实 `dq/dθ` 等同。对应测量行见
[`docs/research/spec57-measurability.md`](docs/research/spec57-measurability.md) 的
「贪心翻牌率代理」行——该行给出精确定义引用与取证命令，当前状态为**证据不足**
（缺少逐样本配对产物），不进入任何结论句。

## 完整性审计

### 禁止词扫描

```bash
grep -rnE 'sorry|admit|native_decide|^axiom' proofs --include='*.lean'
```

无任何命中（退出码 1）。注释中也不含这些词。包内无 `sorryAx`。

### `#print axioms` 汇总（按模块）

网格命题全部是同一 `ℚ` 空间上的可判定格点命题，证明项经 kernel 检查（`decide` 不
使用 VM 信任）。本次复核对包内 **263 条定理声明全部**逐条执行 `#print axioms`：临时探针
从 `Frontier` 的全部叶子模块解析定理名，执行 `lake env lean`，退出码 0，完整输出保存在仓库外
`review-fix-runs/all-axioms.txt`（探针与名称映射分别为同目录 `all_axioms_probe.lean`、
`all_axioms_names.txt`）。T1–T5 与 ST 的公开定理测试也各自运行同一检查。完整结果如下；**全部 263 条
的公理集合都是 `[propext, Classical.choice, Quot.sound]` 的子集，无 `sorryAx`，也无任何自定义公理**。

| 模块 | 定理数 | 公理集合 |
| --- | ---: | --- |
| `Layers/Prob` | 7 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Layers/LayerTags` | 1 | `[propext, Classical.choice, Quot.sound]` |
| `Layers/Protocol` | 2 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Bridge/RewardIdentity` | 2 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Estimator/Variance` | 14 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Estimator/Baseline` | 12 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Estimator/Direct` | 9 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Mechanism/Reward` | 14 | 12 条 `[propext, Classical.choice, Quot.sound]`；2 条 `[propext, Quot.sound]`（`mech_capacity_nonempty`、`mech_capacity_sensitivity`） |
| `Mechanism/NonImplication` | 3 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Mechanism/BayesAct` | 4 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Mechanism/Bimodal` | 33 | 32 条 `[propext, Classical.choice, Quot.sound]`；1 条 `[propext]`（`bimodal_premium_boundary_closed_form`） |
| `Mechanism/BimodalBayesAct` | 31 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Mechanism/RewardIdentityFailure` | 13 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Grid/BridgeGrid` | 6 | 3 条 `[propext]`；3 条 `[propext, Classical.choice, Quot.sound]` |
| `Grid/VarianceGrid` | 15 | 4 条无公理；3 条 `[propext]`；8 条 `[propext, Classical.choice, Quot.sound]` |
| `Grid/BaselineGrid` | 6 | 1 条无公理；2 条 `[propext]`；3 条 `[propext, Classical.choice, Quot.sound]` |
| `Grid/MechanismGrid` | 15 | 4 条无公理；3 条 `[propext]`；8 条 `[propext, Classical.choice, Quot.sound]` |
| `Grid/DirectGrid` | 4 | 2 条无公理；2 条 `[propext, Classical.choice, Quot.sound]` |
| `Audit/InformationState` | 4 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Grid/InformationStateGrid` | 6 | 3 条 `[propext, Classical.choice, Quot.sound]`；1 条 `[propext]`；2 条无公理 |
| `Audit/JointPolicy` | 5 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Grid/JointPolicyGrid` | 2 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Audit/RewardComparison` | 2 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Grid/RewardComparisonGrid` | 1 | `[propext, Classical.choice, Quot.sound]` |
| `Audit/EstimatorComparison` | 8 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Grid/EstimatorComparisonGrid` | 10 | 5 条无公理；1 条 `[propext]`；4 条 `[propext, Classical.choice, Quot.sound]` |
| `Audit/PolicyOptimization` | 9 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Audit/PaperAccuracy` | 6 | 全部 `[propext, Classical.choice, Quot.sound]` |
| `Audit/SegmentTraining` | 12 | 11 条 `[propext, Classical.choice, Quot.sound]`；1 条无公理 |
| `Audit/PromptComparison` | 7 | 6 条 `[propext, Classical.choice, Quot.sound]`；1 条无公理 |

合计：**227** 条依赖 `[propext, Classical.choice, Quot.sound]`，**2** 条依赖
`[propext, Quot.sound]`，**14** 条只依赖 `[propext]`，**20** 条不依赖任何公理（合计 263）。

只在 `[propext]` 下的 14 条（网格整数恒等式/不等式与一条数值恒等式）：

`grid_reward_bridge`、`grid_reward_ge_half`、`grid_reward_eq_half_at_witness`、
`grid_mech_reward_ge_half`（别名）、`grid_format_invalid_zero`、
`grid_format_valid_invalid_gap`、`grid_total_variance_2x2`、`grid_cond_var_strict_order`、
`grid_total_var_order_closed_form`、`grid_baseline_factor`、`grid_loo_factor`、
`bimodal_premium_boundary_closed_form`、`grid_t1_det_verifier_witness`、`grid_t4_snr_identity`。

不依赖任何公理的 19 条（`decide` 闭项判定）：

`grid_total_var_witness_A`、`grid_total_var_witness_B`、`grid_cond_var_order`、
`grid_total_var_order_boundary_attained`、`grid_tis_truncation`、`grid_capacity_domain`、
`grid_capacity_below_boundary`、`grid_capacity_sensitivity`、`grid_mech_impute`、
`grid_deriv_bound`、`grid_direct_term_difference_quotient`、
`grid_t1_stochastic_properness_witness`、`grid_t1_marginal_not_conditional_witness`、
`grid_t4_baseline_moments`、`grid_t4_scale_compensated_zero_signal`、`grid_t4_rao_blackwell_share`、
`grid_t4_weighted_baseline_condition`、`grid_t4_zero_variance_group`、`segment_zero_mask_retains_reward`。

`Classical.choice` 只出现在证明 term 的有限和重排与 `Finset` 过滤中，不引入任何
关于策略、分布或奖励的额外存在性假设。

### `lean4checker` 复核

**未执行（不可用）**。`lean4checker` 未安装在本机（`command -v lean4checker` 无输出，
toolchain 只带 `leanchecker`/`leanchecker-paranoid`），且无法在本票内获取并构建。
作为替代，尝试了 Lean 自带的独立 kernel 重放 `lake env leanchecker Frontier`：该
进程在重放 Mathlib 依赖闭包时被系统杀死（exit 137，内存压力），未能完成。因此本包
的 kernel 可信度依据是：`lake build` 退出码 0（所有证明项经 Lean kernel 检查）、
`decide` 走 kernel 而非 VM、以及上面的 `#print axioms` 全表。`lean4checker` 的
独立复核留作后续可选步骤，未在本票声明为已完成。

## 换名检验

规则：把「rubric-rlcr」替换为任意方法名后仍然成立的命题，不计入方法性质。

**结论（如实化）**：**没有一条定理的数学内容只在 rubric-rlcr 这个名称下成立。**
本包的每条定理都是关于包内显式定义的函数（`FinProb`/`E`/`Var`、`rewardOf`、
`impute`、`solveFits`、`rewardQ`）的全称数学陈述；换掉方法名不会使任何一条变成假命题，
也不会使任何一条的证明失效。理由分三类：

1. **纯代数/概率**（E2、E3 分解、E4 缩放与 LOO、E5 导数与界、全部网格整数命题）：
   对任意方法成立，甚至不引用任何方法名。
2. **以本包函数为前提的解析/协议定理**：`est_cond_var_zero_of_det` 的前提是
   `IsDetGiven d Y X`（不含 rubric-rlcr 符号）；`est_label_arm_cond_var_pos` 只要求两个
   不同标签值在切片内各占正质量；`est_direct_*` 只涉及 `rewardQ` 的解析性质；
   `mech_*` 只涉及 `rewardOf`/`impute`/`solveFits` 的代数与协议性质。换成别的方法名后，
   它们不再是「该方法」的陈述，但数学内容不变。
3. **参数实例化**：方法性质**不在定理的符号里，而在把方法参数代入定理的方式里**：
   - 打分段 greedy ⇒ 置信度是解题文本的确定函数 ⇒ `IsDetGiven` 成立
     ⇒ `est_cond_var_zero_of_det`（条件方差为零），并支撑
     `est_cond_var_order_but_total_var_undetermined` 的确定性一臂；
   - 标签在训练温度下仍随机 ⇒ 两标签切片有正条件方差
     ⇒ `est_label_arm_cond_var_pos` 与两条总方差见证；
   - 标签占用长度上限 ⇒ 容量域 ⇒ `mech_capacity_gap`、`mech_capacity_sensitivity`、
     `grid_capacity_domain`、`grid_capacity_below_boundary`；
   - 打分段进入奖励（ADR-0001）⇒ 直接依赖项存在 ⇒ `est_reward_deriv_q` 与
     `est_direct_terms_vanishing_off_flips`、`est_direct_supported_on_flips`；
   - TIS 截断来自训练路径 ⇒ `est_tis_truncation_differs_witness`；
   - GRPO 式组内比较 ⇒ E4 的基线代数（任何分组方法都成立）。

**换名后失去意义的条目**（它们仍真，但不再描述被换名的方法）与其依赖的实例化：

| 条目 | 依赖的实例化 | 换名后 |
| --- | --- | --- |
| `est_cond_var_zero_of_det`、`est_cond_var_order_but_total_var_undetermined` | 打分段 greedy 打分 | 不再描述该方法；数学内容仍真 |
| `est_label_arm_cond_var_pos`、两条总方差见证 | 训练温度下标签仍随机 | 同上 |
| `est_reward_deriv_q`、`est_reward_deriv_q_mem_Icc`、`est_reward_chain_rule`、`est_direct_*` | 打分段置信度进入奖励（`rewardQ`） | 变成关于 `rewardQ` 的解析定理 |
| `mech_reward_ge_half_of_format_valid`、`mech_imputed_reward_ge_half`、`mech_capacity_gap`、`mech_capacity_sensitivity` | 置信度标签、重问填补、无标签开销 | 不再描述该方法 |
| `est_tis_truncation_differs_witness` | TIS 截断路径 | 只描述训练路径的一种限定 |
| 全部 `grid_*` | 本包的 `rewardScale = 800` 标度与协议函数 | 仍真，但不再是该方法的网格 |

把上述任何一条读成「rubric-rlcr 的优势」都是本包明确避免的错误。

## 独立反例审查记录

审查方式：一个**独立子代理**（`general-purpose`，全新的上下文）只收到从 Lean 源码
摘出的定理陈述、前提与定义（不含证明，不含仓库路径）；任务是逐条构造反例或指出前提
缺失。审查对象是两轴评审前的 51 组陈述；本票新增的
`est_constant_baseline_at_piTheta`、`grid_format_valid_invalid_gap`、
`grid_capacity_below_boundary`、`grid_mech_impute_empty_boundary` 是直接计算/`decide`
的算术陈述，未重新送审（已在构建中经 kernel 检查）。

**结论：未发现任何假命题。** 51 组陈述（把成对定理合并计）全部成立。审查方同时提出
以下方法学弱点，本包如实记录并给出处置：

1. `est_l2_not_determine_l1_witness` 中的条件变量取 `Y = id`，`id` 是单射，使
   `IsDetGiven` 自动成立。定理内容因此只是「同一 `0/1` 判定函数在不同分布下有不同
   期望」。处置：**保留不改**。在模型口径里 `Y = id` 表示「每个解题段是独立样本，
   `c` 是它的确定函数」——L2 确定性在这一模型中本就是逐段确定；定理要展示的正是
   「逐段确定不固定跨段的 L1 平均」，即两个分布对 `Y` 的不同加权给出不同期望。
   该限制已写入定理 docstring 与 TeX 的跨层非蕴含段。
2. `est_var_zero_not_imply_param_indep_witness` 是两项事实的合取：在有限 `ℚ` 空间上
   常值函数方差为零，以及 `q(θ)=θ²` 在 `θ=1` 处导数为 `2`。二者属于不同域，由
   定理本身并不构造跨域对象。处置：**保留不改**，因为没有任何单一 Lean 类型能同时
   承载 `ℚ` 方差与 `ℝ` 导数；「同一确定性函数既是零方差的又是参数相关的」这一读数
   是两域拼接的解释，已在 docstring、README 与 TeX 中显式标为形式化边界，不作为
   Lean 定理。
3. 部分网格命题（如 `grid_total_var_witness_A` 的 `4800 > 64`、`grid_cond_var_order`、
   `grid_capacity_sensitivity`）是纯整数算术，不引用包内定义。处置：**保留不改**；
   它们在设计上就是见证/attainment 证据与网格判定，已在换名检验中归入「通用数学」，
   从不作为方法性质或全称定理出售。

审查方另确认两条技术关切无问题：(a) `est_total_variance` 在零质量切片上安全——该切片
所有权重为零，`sliceVar = 0`，`CondMean.spec` 退化为 `0 = 0`，`c y` 的任意取值不影响
两侧；(b) E4 的三条前提对每个 `K ≥ 2` 都可满足（取 `Ω = Fin K × Fin 2` 上的均匀分布，
`D_i` 在块 `i` 上取 `±1`，`X_i` 在块 `i` 的 `t=0` 半边取 `2Kg`），因此 E4 不是空前提。
本票把 `hscore` 从两条 X-基线恒等式中移除后，`est_baseline_hypotheses_satisfiable_witness`
仍同时验证三条前提的联合可满足性，该结论不受影响。

## 形式化边界

1. **概率模型**：有限支撑、`ℚ` 值权重，不使用测度论；不构造乘积测度，不形式化条件
   独立本身。E4 的三条期望前提是「给定题目时组内 rollout 独立 + score 均值为零」的
   代数后果，定理不声称从独立性推出它们。
2. **层纪律**：T1（#126）的 `Audit/InformationState` 以 `FinProb` 上的可测信息状态 `Y`（解题段）为条件变量，区分确定性 verifier 的 `c_det(Y)`（条件方差为 `0`）与随机潜在正确性的 `E[C|Y]`（条件方差 `p(1-p)`），不把跨层 L1 逐题正确率与 L2 条件方差混同。除 `Mechanism/BayesAct.lean` 的论文形状 Bayes act 与
   `Mechanism/BimodalBayesAct.lean` 的双峰 Bayes act 外（二者都把信息状态下的正确概率
   `p ∈ [0,1]` 作为参数，是协议/机制事实，不涉及任何条件方差），本包**没有**任何以 L1
   逐题正确率 `p` 为前提或结论的定理。L2 的符号是
   `Frontier.Layers.Prob` 中定义的 `IsDetGiven`；`Frontier.Layers.LayerTags` 的跨层
   见证也使用它（其结论改用 L1 符号 `L1Rate`）。**以 `IsDetGiven` 为前提的切片定理只
   出现在 `Frontier/Estimator/Variance.lean`** 的分解与见证中。T4 增加冻结 rollout 的梯度期望、二阶矩、方差、SNR 与 Rao–Blackwell 条件方差对照；T2（#127）的 `Audit/JointPolicy` 复用 `Audit/InformationState`，其网格 `Grid/JointPolicyGrid` 只依赖 `Layers/Protocol`；T3（#128）的 `Audit/RewardComparison` 与其网格 `Grid/RewardComparisonGrid` 只依赖 `Layers/Protocol`；T5（#130）的 `Audit/PolicyOptimization` 直接 import `Mathlib`，形式化有限策略更新，不依赖包内其他模块，也不形式化 Python 逐步轨迹。以上均不声称真实 LLM 训练结论。包内不存在把
   `Var(q|y)=0` 与 `p ∈ (0,1)` 并列的命题（不复活 #33）。
3. **协议谓词**：格式谓词是抽象 `Bool`，解析器、正则、math-verify 判定、重问触发与
   有效值来源均按协议事实引用，不形式化。ECE 的等宽分桶在 Python 侧完成，Lean 只有
   单桶代理 `|E Q − E C|`。
4. **E6/TIS 与 ESS**：所有无偏陈述只对截断前理想估计器与同步 `π_θ`
   （`trainer_mode = sync`）成立；截断后的偏差不声称。ESS 定义为
   `ESS = (Σ w)² / Σ w²`（重要性权重 `w`），在 spec 中只是判断前提是否可信的**诊断
   前提**，不是定理：本包没有为 ESS 陈述任何 Lean 命题，它也不出现在任何结论句中。
5. **E7 与等 token 预算**：方差比较只在「固定每题 K 条 rollout、每条一次贪婪打分」下
   定义；等生成 token 预算下的方差优势**不声称**，无对应 Lean 定理。
6. **E5 两域拼接**：概率侧为 `ℚ`、解析侧为 `ℝ`；两域只在陈述层拼接，没有任何 Lean
   定理跨域连接一个 `ℚ` 方差与一个 `ℝ` 导数。翻牌率代理是数据侧定义，不是定理（见上
   一节）。
7. **不在证明目标内**：结果指标（Accuracy/AUROC/ECE/Brier）的支配或预测；多步、跨
   batch、总体估计量、收敛率、样本复杂度；MM 或单调改进；校准不劣化；`K>1` 采样打分
   实现。
8. **M4 的豁免说明**：M4 三条定理的名称与结论含 Brier / ECE / Accuracy 字样，这是
   陈述「不蕴含」所必需的指称；它们**只以「更高奖励但代理更差」的反例形式出现**，
   不构成任何结果指标结论（对应 #61 的验收口径：「不出现结果指标名称作为结论」指不
   出现「某方法指标更优」这类结论，反例中的指称不在此列）。
9. **网格层**：整数标度 + kernel `decide`，是反例判定与 attainment 证据，不替代全称
   定理。
10. **入口**：spec #57 不新增 Python 测试或运行时入口；spec #125 新增统一研究审计入口
    `scripts/audit_information_state.py`（按声明覆盖 T1–T6；旧 `scripts/audit_joint_policy.py` 已删除），
    并提供独立精确复算 `scripts/recompute_information_witness.py`、`scripts/recompute_joint_policy.py`、
    `scripts/recompute_estimator_study.py` 与 `scripts/recompute_policy_optimization.py`，
    不修改生产 `RewardEntry`、默认奖励配置或训练路径。T4 的 `estimator_study` 对照与 T5 的
    `policy_optimization` 对照均在同一命令中运行；T6 在真实材料缺失时输出 `insufficient_evidence`，
    显式轨迹输入时按字段执行精确测量或逐项降级。

## 与 ADR-0001–0004 及 #46–#50 裁定的关系

- **ADR-0001**：打分段纯推理是 E5 直接依赖项存在的根因。E5 形式化 `∂R/∂q = c − q`
  及其链式法则；「直接项不被 score-function 项吸收」是对估计器定义的论证，不是 Lean
  定理。本包不声称校准改善，不改 loss mask。
- **ADR-0002**：奖励按论文**代码形式** `R = 1/2 + c/2 + (1 − (c−q)²)/2`（即
  `1 + cq − q²/2`），不是论文正文 Eq. 8；E2 与 M1–M3 均引用该形式。
- **ADR-0003**：打分器与策略共享权重会漂移；「同一策略点」只在共享基座权重处有定义，
  漂移测量是前提而非定理。E4 的全部无偏陈述带 `π_θ` 下标与同步训练默认。
- **ADR-0004**：三 policy 命名与 TIS 的来源；本包不改训练路径，E6 把 TIS 的适用
  范围写成本包的显式限定。
- **#46**：结果指标的支配或预测不作证明目标；只做单步、单组闭式量；旧证明只继承纯
  代数恒等式，不继承任何严格优势结论。已由「不在证明目标内」清单落实。
- **#47–#50**：符号表/条件化纪律/奖励-指标恒等式的桥引理角色/估计器随机源与偏差项
  叙述位置，分别对应 E2（桥引理而非 headline）、E3（三层条件化纪律）、E4
  （`π_θ` 与同步默认）与 E6（截断前后两个估计器）。本包不新增 ADR。

## 不继承声明

- **不继承 PR #23/#55 的任何结论。** 旧包的 49 条定理已由 #55 整体回滚；本包从零
  重建，只重新证明了纯代数恒等式，且每条都重新检查前提与层标签。旧包的严格优势、
  弱/严格帕累托支配、「没有机制能打败 RLCR 理想极限」类 headline、以 `risk` 为名的
  Brier 结果指标结论一律不出现。
- **不复活 #33 的测度论路线。** 不出现把 L2 陈述（如 `Var(q|y)=0`）与 L1 量
  （如 `p ∈ (0,1)`）并列的命题；L2 条件陈述只在 `Frontier/Estimator/Variance.lean`
  的分解步骤与见证内部出现。
- 任何无 `π` 下标的「无偏」陈述都不是本包的命题：所有无偏读法都带 `_at_piTheta`
  后缀与同步训练默认，或显式标注为理想估计器。

## 与其他 ticket 的接口

- E2/E3/E4/E5/机制层的分节文件 `tex/sec-*.tex` 各自由 #58–#62 交付；本票最初只做汇总
  导入、`main.tex` 合编与 README 定稿，未改动叶子模块的数学内容。两轴评审修复轮
  （本文件所在的提交）按评审清单修改了 layer 标注、E4 前提、网格命题、命名与文档；
  逐条清单见本次提交的 message 与 `git show`；不引用仓库外笔记。
- #64 的可测性表在 `proofs/docs/research/`（见下块）；本票不修改其内容。

<!-- ticket-64 -->

### 可测性表与证据边界（ticket #64）

完整表见 [`docs/research/spec57-measurability.md`](docs/research/spec57-measurability.md)。
固定 revision `d035c9cd46eee7af111c52914510a95e386aa104`、运行
`rubric-rlcr-20261209-051727-d035c9c`：共 10 行，有值 4 行（解析失败率、重问成功率、
平均置信度、置信度分桶直方图），证据不足 5 行（`Var(q|y)`、贪心翻牌率代理、
ties/跨 outcome tie 对、不同取值数/众数占比、复算完整性），不适用 1 行
（`trainer_mode: sync` 下的 ESS 与 IS 权重分位）。证据不足行不进入任何结论句；
T10 报告的 45.17% 等训练 batch 数字只作二手记录。表中证据不足/不适用行的「命令」列
给出用于确认证据不足（或判定不适用）的只读命令；翻牌率行引用本文件的
`<!-- ticket-62 -->` 代理定义。

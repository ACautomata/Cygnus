# spec #125 最终审计报告（T6 / #131）

> 范围：本报告汇总 spec #125 的 T1–T6 交付，只给出一个首选方向，不实施生产改动或 ADR 修订。
> 历史证据运行目录在仓库外：`/Users/junran/Documents/cygnus-spec125-notes/t6-runs/`；本次评审修复复核日志在
> `/Users/junran/Documents/cygnus-spec125-notes/review-fix-runs/`；发布准备目录：`/Users/junran/Documents/cygnus-spec125-notes/release-spec-125/`。

## 0. 结论摘要

- **首选方向（四选一）**：**保留奖励并修改估计器**。
- **决定性观察**：论文 Brier 奖励的 fixed-`F` properness 与确定性 verifier 完整信息状态下所有严格 proper 奖励的正确率排序都不变（T1/T2 Lean 证明与精确有理数见证）；T3 的 10 个奖励形状候选（log、spherical、更大 Brier 权重、双峰）由已确认的 T2 缺陷与声明扩展推导得出，在同一冻结原子与确定性精确枚举（无随机抽样、无重采样）下都没有修复跨联合策略的正确率倒排，且部分候选引入无界端点、低正确率单调性反转或改变概率型目标本身。相对地，T4/T5 在冻结 rollout 与有限策略原型上显示估计器存在可精确指认且可修正的偏差与方差问题：self-inclusive 组均值基线有偏，leave-one-out（LOO）在声明条件下无偏；精确置信度期望（Rao–Blackwell）把条件方差占比 1/5 消去并使 SNR² 达到 1；T5 有限策略优化中 `paper_leave_one_out_exact_expectation` 的精确终态目标高于 self-inclusive（主例精确差 0.040468，偏差 L2² 19/4608→0）。这些是**有限原型结论**，不宣称解释了真实 LLM 训练或论文实验现象，也不是对论文 Theorem 1 证明错误的指控。
- **最强仍成立反驳**：成立的是**定理适用范围的过度外推**，不是 Brier 错误、不是估计器缺陷、也不是价值取舍——论文 Theorem 1 是固定候选答案 `y`、外生 `p_y` 的静态结论，不能直接推出跨联合策略的“联合奖励最优保持正确率/条件校准”。这一点仍成立。
- **数学反例存在性结论（独立）**：在有限声明环境中存在显式、可手算、Lean 证明与精确有理数复算的跨策略正确率倒排反例（确定性 verifier 的边际—条件差距 `9/8 < 5/4`；随机潜在正确性的策略 A 正确率 `2/5`、联合奖励 `6/5` 优于策略 B 正确率 `1/2`、联合奖励 `9/8`）。
- **论文实验现象相关性结论（独立）**：**insufficient_evidence（证据不足）**。官方材料没有未聚合数学训练 rollout，未发现满足 question/group/解题段/confidence/outcome/reward components/token/logprob/mask 的输入；无法测量反例机制在论文训练轨迹上的发生频率，也无法复算冻结 actor 梯度。不得用合成有限见证冒充论文实证反证。
- **未完成/未验证**：官方未聚合训练轨迹材料仍然缺失，因此 `examples/audit/real-material-spec125.json` 仍输出 `insufficient_evidence`、`input_sha256 = null`；显式提供轨迹输入的完整/部分字段路径已实现并由仓库内 witness 夹具验证（`trajectory_input_kind = witness`，不冒充论文官方 rollout）：完整路径精确计算倒置频率与冻结 actor score 代理梯度，缺字段时逐项降级并列出缺失字段。有限样本训练可达性、真实 LLM 策略空间、任意连续严格 proper scoring rule 全分类、真实模型参数 Jacobian 的梯度仍未证明/未实测。

## 1. 真实材料审计与证据能力降级

### 1.1 来源与检查范围

一手来源固定为官方 RLCR 仓库 commit `be2624b1753d738b9552df4dd6d50ac33b3668ee`（2025-08-20T18:34:46Z，message `Update README.md`）、Hugging Face collection `mehuldamani/rlcr-68912f9731b0bce30e4cc8c0`、数据集 `mehuldamani/big-math-digits` 与模型 `mehuldamani/big-math-digits-v2-brier-base-tabc` 等公开文件树，以及 arXiv:2507.16806v2/ICLR 2026 LaTeX 源码 `iclr2026_conference.tex`。核实记录见 `/Users/junran/Documents/cygnus-spec125-notes/primary-sources.md`。

未聚合轨迹审计通过统一命令执行（不是临时脚本或合成数据）：

```bash
python scripts/audit_information_state.py \
  --input examples/audit/real-material-spec125.json \
  --output /Users/junran/Documents/cygnus-spec125-notes/t6-runs/real-material-report.json
```

结果：`status = insufficient_evidence`，退出码 0；`trajectory_inputs = []`；`input_sha256 = null`（**不存在输入哈希，不推断或生成哈希**）；`trajectory_input_classification = {kind: unspecified, is_official_real_data: false}`；`semantics.official_paper_rollouts_claimed = false`；`declaration_sha256 = 443a05502bb309cd12f43ee332c1f5ec24ae3ff547bce426c44abdb5966b0f5b`（仅标识声明文件）；软件版本 `python 3.12.15`、`package 0.1.0`、`leanprover/lean4:v4.36.0`、Mathlib `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`（以报告中的 `software.mathlib_rev` 字段为准）。

显式轨迹输入路径由三条仓库内 witness 声明验证（均为 `trajectory_input_kind = witness`、`official_real_data_supplied = false`，只验证字段校验、精确复算与逐字段降级路径，不是论文官方 rollout）：

```bash
python scripts/audit_information_state.py --input examples/audit/real-material-witness-complete.json --output /path/outside/t6-witness-complete.json
python scripts/audit_information_state.py --input examples/audit/real-material-witness-degraded.json --output /path/outside/t6-witness-degraded.json
python scripts/audit_information_state.py --input examples/audit/real-material-witness-no-confidence.json --output /path/outside/t6-witness-no-confidence.json
```

实测：`complete` 返回 `status = measured`、`counterexample_frequency = 1/2`（2 个可判定 group 中 1 个严格倒置）、`frozen_actor_gradient_recomputation = 3/32`（2 个 group、4 条 rollout、5 个 masked token，token 贡献 `a = 0`、`b = 3/32`）；它记录的是不含模型参数 Jacobian 的冻结行为策略 score 代理梯度。`degraded` 缺少 `logprob`、`mask`，返回 `partially_measured`：频率仍为 `1/2`，梯度降级为 `insufficient_evidence` 并列出缺失字段；`no-confidence` 缺少 `confidence`，返回 `partially_measured`：频率降级并列出缺失字段，梯度仍为 `3/32`。

### 1.2 已检查路径及“为什么不是未聚合训练 rollout”

| 来源 | 已核实内容 | 为什么不是未聚合训练 rollout |
| --- | --- | --- |
| GitHub `data/big-math-digits/{train,test}` | 5 列题目输入 `problem/answer/source/domain/llama8b_solve_rate`；train 30,000、test 1,000 | 纯题目/参考答案，无生成、置信度、奖励或 logprob |
| GitHub `eval_outputs/Math-models/*` | test split 的 `temperature=0, n=1` 输出：`output_0`、`evals`、`c_lengths`、`confidence_levels`、`conf_format_adherence` | 是测试集评估，不是训练时 on-policy rollout；无同题 K 样本组、无独立解题段字段、无 token/logprob/mask、无分项奖励、无 step/checkpoint 维度 |
| HF `mehuldamani/big-math-digits` | 仅 train/test 两个 parquet，同为 5 列输入 | 无 rollout |
| HF collection `rlcr-68912f9731b0bce30e4cc8c0` | 10 项（2 数据集 + 8 模型） | 没有训练 rollout 数据集 |
| HF 模型仓库（如 `big-math-digits-v2-brier-base-tabc`） | 权重、tokenizer、`training_args.bin`、`trainer_state.json`（46 条每 5 步批均值标量，如各 `rewards/*`、`reward`、`reward_std`、`loss`、`grad_norm`、`completions/mean_length`） | 只有聚合标量，无逐题/逐 rollout 记录，无 token/logprob/mask 文件 |
| 训练代码 `GRPO_Trainer.py:630–741` | token/logprob/mask/advantage 只在训练内存中；日志只记录分项奖励均值与长度均值，`log_completions=True` 时仅向 wandb Table 写每步前 3 条 prompt/completion/分项奖励 | 不落盘全量 token/logprob/mask/advantage；即使 wandb 可访问也只有 3 条文本与分项标量 |
| W&B `grpo/runs/k7235xfk` | 匿名 GraphQL 返回 `{"data":{"project":null}}` | **未核实**；即使公开也不含全量 token/logprob/mask |

### 1.3 缺失字段与逐项能力降级

统一命令输出 `missing_fields` 为全部 9 项，且 `counterexample_frequency` 与 `frozen_actor_gradient_recomputation` 均为 `status = insufficient_evidence, value = null`，`no_substitute_values = true`。逐项降级：

| 字段 | 能力降级 |
| --- | --- |
| `question`（题目） | 无法按题目组织与配对样本，无法定义同题组或题级聚类区间；反例机制发生频率失去题目维度 |
| `group`（同题组） | 无法确认同题 K 条 rollout 分组，无法复算组内中心化 advantage 或冻结 actor 的组归一化梯度 |
| `solve_segment`（解题段） | 无法定位信息状态 `F` 的解题段，无法重打分、复算条件正确率或条件 Brier 风险 |
| `confidence`（置信度） | 无法计算论文 Eq.8/代码奖励的 Brier 项，无法测量条件校准、置信度分布或反例机制触发频率 |
| `outcome`（正确性结果） | 无法判定每条 rollout 正确性，无法测量准确率、反例机制发生频率或奖励正确性分量 |
| `reward_components`（奖励分量） | 无法核对格式/准确率/Brier 分量与总奖励关系，也无法核对奖励形状候选 |
| `token`（token 序列） | 无法按 token 对齐生成文本、掩码与 log-prob，无法复算策略梯度 |
| `logprob`（逐 token log-prob） | 无法复算冻结 actor 的行为策略 score function、per-token log-prob 或 ratio；冻结 actor 梯度复算降级为 `insufficient_evidence` |
| `mask`（loss mask） | 无法区分参与 loss 的 completion token 与 EOS 之后/截断填充 token，无法复算真实梯度权重 |

**两个独立结论必须分开**：①“数学上存在反例”已在有限声明环境中被证明与精确复算（见 §2–§3）；②“该反例解释论文实验现象”在缺少真实轨迹材料时是 `insufficient_evidence`，不能相互冒充。T6 对显式轨迹输入按字段逐项降级：频率需要 `question/group/solve_segment/confidence/outcome/reward_components`，冻结 actor score 代理梯度需要 `group/reward_components/token/logprob/mask`；缺失字段只在对应测量中记为 `insufficient_evidence`，其余测量仍按实际输入精确复算，绝不生成替代数值。

## 2. Steelman、信息状态纪律与桥梁命题

### 2.1 Steelman 与信息状态

论文 `iclr2026_conference.tex` L216 主张输出 `(y,q)` 同时最大化最可能正确答案与校准置信度；Theorem 1（L387–413）固定候选 `y` 与外生 `p_y`，证明 L1398–1413 先把不含 `q` 的正确性项移出 `argmax_q`，再由 Brier properness 得 `q=p_y`；L1488–1491 在逐点 `p_y` 比较中使用 `W(p)=p²`；脚注 L405–407 承认生成答案后的客观对错已确定，`p_y` 至多是主观不确定性。最强解释是显式区分：

- `G`：答题前信息；`F`：报告置信度时信息，含解题段与分析，`Q` 对 `F` 可测；`p_G=P(C=1|G)`，`p_F=P(C=1|F)`；
- 确定性 verifier：`C=c_det(F)∈{0,1}`；随机潜在正确性：`C|F~Bernoulli(p_F)`；两者不能共享无下标 `p`；
- 格式有效时官方代码主奖励是 `R_code = 1 + R_Eq8/2`，其中 `R_Eq8 = C - (Q-C)²`；组内中心化后 advantage 只差常数倍率，这不是“代码目标与 Eq.8 不同”。

### 2.2 桥梁命题状态表

| 桥梁/声明 | 状态 | 证据与边界 |
| --- | --- | --- |
| 固定 `F` 报告奖励最优：`Q=p_F` 唯一最大期望奖励 | **已证明** | T1 `audit_paper_reward_cond_decomp` / `audit_cond_brier_risk_decomp`；T2 `audit_expectation_fine_conditional_mean`、`audit_joint_bayes_second_moment_eq_variance_add_accuracy_sq`；`#57` Bayes act |
| 边际最优 `q=E[p_F\|G]` 蕴含 `F` 条件最优 | **显式反例** | 确定性 verifier 共享答案见证：边际 `q=1/2` 得 `9/8`，完整信息 `q=1,0` 得 `5/4`；`audit_marginal_not_conditional_counterexample`、`grid_t2_deterministic_marginal_counterexample` |
| 完整 `F` 的确定性 verifier 联合最优保持正确率 | **已证明** | `p_F=c_det`，`E[p_F²]=E[C]`；`audit_deterministic_bayes_value_eq_accuracy`、`audit_deterministic_joint_optimum_preserves_accuracy` |
| 随机潜在正确性的跨策略联合最优保持正确率 | **显式反例** | A 正确率 `2/5`、联合奖励 `6/5`；B 正确率 `1/2`、联合奖励 `9/8`；`E[p_F²]=Var(p_F\|G)+E[C\|G]²`；`grid_t2_stochastic_accuracy_inversion` |
| 有限样本/非平稳策略梯度训练达到总体最优 | **未解决** | 无训练可达性、收敛率或真实 LLM 轨迹证据；T5 进一步显示静态最优≠迭代可达（见 §5） |
| 大 Brier 权重或其它严格 proper 形状修复跨策略正确率排序 | **被反例否定** | T3 10 候选在同一冻结原子上比较；`audit_brier_extra_weight_static_low_rate_reversal`、`grid_t3_brier_extra_weight_inversion` |
| 直接奖励形状改动（双峰）作为概率型 proper reward 替代 | **范畴不成立** | 双峰是判定型置信度目标，不参与概率型 Brier properness 反证（ADR-0007 范围） |

## 3. 最强仍成立反驳、被否定批评与分类

**最强仍成立反驳**：Theorem 1 的逐点 `p_y` 静态结论被外推到跨联合策略时，出现“联合期望奖励更高的策略正确率更低”的显式反例；论文没有给出从固定 `y` 的 properness 到跨策略/条件校准的桥梁。分类：**定理适用范围的过度外推**。它不是：

- Brier 不 proper（错误）：固定 `F` 下 `Q=p_F` 仍是 Bayes act；
- 单次 Brier score 对条件 Brier 风险有偏（错误）：期望恒等式直接成立；
- 代码奖励目标与 Eq.8 不同（错误）：格式有效时 `R_code=1+R_Eq8/2` 为正仿射；
- 确定性 verifier 也会产生随机正确率倒置（错误）：完整报告状态下 `c_det²=c_det`；
- 旧第二矩公式 `E[p_F²]-E[C]=Var(p_F)`（被否定）：正确式为 `E[p_F²]-E[C]=Var(p_F)-E[C](1-E[C])`，即 `E[p_F²]=Var(p_F)+E[C]²`；
- 估计器或双峰奖励推翻 properness（不成立）：估计器问题属于估计器层；双峰是判定型目标的不同产品选择。

被否定批评清单（T2 报告与 T3 `preserved_criticisms` 一致）：`properness`、`risk_unbiasedness`、`affine_reward`、`deterministic_accuracy`、`variance_identity`、`estimator`、`bimodal_scope`。

## 4. 候选原型对照观察（T3 / T4）

### 4.1 奖励形状候选（T3，同一冻结原子 + 确定性精确枚举）

10 个候选，仅 `paper_code` 保留为基线（`recommendation = keep_paper_reward_no_replacement`；T3 自限范围：T4/T5 才决定是否组合估计器）。全部使用同一冻结原子，没有换样本制造有利结果；`randomness = "none; deterministic exact enumeration with no resampling"`，不是共同随机数抽样或重采样。候选集合由同一冻结定律上已确认的 T2 缺陷推导，再加上声明中的扩展与排除项：`joint_accuracy_inversion` 与 `marginal_to_conditional_bridge_failure` 均确认后推导出 `logarithmic`、`spherical`；`extra_brier_weights`、`bimodal_taus`、`extra_candidates` 作为声明扩展生成对应候选；`exclude_candidates`（含未知名称校验）记录排除项。报告顶层 `candidate_derivation` 记录 `confirmed_defects`、`extensions`、`excluded_candidates` 与规则，每个候选记录 `candidate_origin`（`baseline`/`derived_from_confirmed_defect`/`declaration_extension`）、`targeted_defect`、`derivation_reason`、`decision`、`decision_reason` 与 `elimination_reason`。

| 候选 | 决定 | 关键观察 |
| --- | --- | --- |
| `paper_code` | retain_baseline | proper 概率型；条件奖励 `93/80`、正确率 `9/20`、Brier `1/8`；最优 answer `b` 奖励 `9/8`；激励 `q=0→0, 1/2→1/2, 1→1`；无低正确率反转；确定答错不优于一半正确率诚实报告 |
| `logarithmic` | eliminate | proper 但 `q=0` 端奖励 `-∞`、`q=1` 端 `+∞`；低正确率反转于 `1/20,1/10,1/4,1/2`；联合奖励最优严格降低正确率 |
| `spherical` | eliminate | proper；低正确率无反转，但联合奖励最优仍严格降低正确率（`7/20` vs 最优正确率 `2/5`） |
| `brier_extra_1/5` | eliminate | 额外 Brier 权重 `1/5`；`q=0` 激励 `-1/10`；低正确率反转 `1/20,1/10`；联合最优仍倒排（第一见证不严格倒排） |
| `brier_extra_1` | eliminate | `q=0` 激励 `-1/2`；反转 `1/20,1/10,1/4`；两个反例见证均严格倒排 |
| `brier_extra_2` | eliminate | `q=0` 激励 `-1`；确定答错优于一半正确率诚实报告；低正确率反转 `1/20,1/10,1/4,1/2`；联合最优仍倒排 |
| `brier_extra_3` | eliminate | `q=0` 激励 `-3/2`；同上且更强不公 |
| `bimodal_tau_1/10`, `bimodal_tau_1/5`, `bimodal_tau_1` | eliminate | 判定型目标（`proper=false`）；条件奖励 `119/100`、正确率 `9/20`、Brier `1/4`；确定答错诚实报告 `13/10 > 1`；低正确率反转全部触发；不是概率型 proper reward 的替代品 |

保留性质：①论文 Brier 项 fixed-`F` properness 与边际校准不变；②确定性 verifier 完整报告状态下所有严格 proper 候选的正确率排序不变；③同一冻结原子无换样本。放弃性质：①strict properness 推出跨联合策略边际正确率排序；②spherical 有界性保证低正确率区域正确率单调；③更大 Brier 权重不改变静态联合排序；④判定型双峰作为概率型 proper reward 替代。未证明：有限样本训练/真实 LLM rollout/策略更新可达性、任意连续严格 proper scoring rule 全分类、T3 不决定 T5 是否组合。

### 4.2 冻结 rollout 估计器对照（T4）

5 个声明的有限冻结策略例子；确定性 verifier 每个解题段只调用一次（`verifier_calls` 分别为 2、2、2、1、0），不重复采样。精确有理数复算全部 `status = match`。

- `t4-det-baseline`：目标梯度 `5/16`。self-inclusive `E=5/32`（偏差 `-5/32`，方差 `7/256`，SNR² `25/28`）；`K/(K-1)` 尺度补偿 `E=0`（零信号）；LOO `E=5/16`、偏差 0、方差 `7/64`、SNR² `25/28`；加权 uniform/segment 偏差 `-5/32`；weighted_confidence 偏差 `-41/256`、`E[b·D̄]=41/256`。首选 `leave_one_out`。
- `t4-det-constant-confidence`：目标 `1/4`；self-inclusive `1/8`（偏差 `-1/8`，方差 `1/64`）；LOO `1/4`（偏差 0，方差 `1/16`，SNR² 1）；尺度补偿 `0`（偏差 `-1/4`）。首选 LOO。
- `t4-det-rao-blackwell`：目标 `1/4`；self-inclusive `1/8`、方差 `5/256`；LOO `1/4`、方差 `5/64`；精确置信度期望（Rao–Blackwell）把条件方差占比 `1/5` 消去：self-inclusive+exact 方差 `1/64`、SNR² 1；LOO+exact 方差 `1/16`、SNR² 1。首选 `leave_one_out_exact_confidence`（rationale 明确：仅在置信度枚举成本可接受时值得实现）。
- `t4-det-zero-variance`：所有臂组内奖励恒定，方差 0；self-inclusive/LOO 零信号，尺度补偿 `E=-11/8` 偏差 `-11/4`。`preferred_arm=null`，`verdict=insufficient_signal`——零/低方差不构成改进证据。
- `t4-stochastic-latent`：所有臂期望梯度 0，零信号；`preferred_arm=null`，`verdict=insufficient_signal`。

### 4.3 有限策略迭代优化（T5）

三个例子：主例（18 臂）、低置信例（8 臂）、零梯度例（4 臂）。精确参考路径对有限 K-rollout 组做确定性枚举（无随机性）；Monte Carlo 路径与各臂共享同一 seed、同一采样预算与同位置的均匀流抽取顺序，但策略更新发散后不保证同一动作轨迹，因此不宣称成对共同随机数样本。三例独立复算均 `status = match`（主例 18 臂/72 精确步/72 MC 步/18 静态最优；低置信 8/32/32/8；零梯度 4/16/16/4）。

- **主例**：初始策略 `(correct_high, correct_noisy, wrong_confident) = (1/3,1/3,1/3)`，K=2、3 步、步长 10。`paper_leave_one_out_exact_expectation` 精确终态目标 ≈`1.479951`、终态准确率 `1.0`（`paper_self_inclusive_sampled` ≈`1.439483`、准确率 ≈`0.926767`）；LOO 相对 self-inclusive 精确终态目标差 `0.040468`，偏差 L2² `19/4608→0`；`paper_scale_compensated` 在 step 0 即零期望梯度，终态`21/16`、准确率 `2/3`；6 个 brier 候选臂被列为 adverse reward arms（未显示稳定收益，仍出现退化/准确率下降）。推荐 `candidate_estimator`，首选 `paper_leave_one_out_exact_expectation`；报告显式区分捆绑改动与单组件对照（见下）。
- **低置信例**：初始 `(correct_low, wrong_low, wrong_zero)=(1/3,1/3,1/3)`，K=2、3 步、步长 5。全部 8 臂在 step 0 出现 `low_confidence_degenerate`；LOO 相对 self-inclusive 精确终态目标差 `0.005940`（准确率 ≈`0.451016` vs ≈`0.390166`），偏差 L2² `127/720000→0`；brier1 臂静态最优动作是 `wrong_zero` 且终态准确率降至 ≈`0.196`/`0.118`。推荐 `candidate_estimator`，首选 `paper_leave_one_out_exact_expectation`。
- **零梯度例**：初始 `(correct_zero, wrong_zero)=(1/2,1/2)`，K=2、3 步、步长 1。全部 4 臂 step 0 零期望梯度、终态目标 `1`、准确率 `1/2`；退化标记含 `low_confidence_degenerate`、`within_group_all_equal_reward`、`within_group_any_equal_reward`；静态奖励最优已达（gap 0）但静态准确率最优未达。选择 `insufficient_evidence`，无首选臂。
- **捆绑改动与单组件对照**：主例首选 `paper_leave_one_out_exact_expectation` 同时改变 `baseline` 与 `confidence_mode`（`preferred_arm_changed_components = ["baseline","confidence_mode"]`、`preferred_arm_is_bundled = true`），不能把收益单独归因于某一组件。同奖励下已运行单组件臂 `paper_self_inclusive_exact_expectation`（仅改 `confidence_mode`）、`paper_leave_one_out_sampled`（仅改 `baseline`）与 `paper_scale_compensated_sampled`，并由 `single_component_estimator_arms` 列出；捆绑臂与单组件臂在同一候选池中按报告声明的统一排名规则比较（依次为精确终态目标降序、初始梯度偏差 L2² 升序、初始梯度方差升序、MC 终态目标降序、臂名升序）。主例中单组件 LOO 臂与捆绑臂精确终态目标同为 `190265063504423053909/128561765292808493624`（≈`1.479951`）、初始偏差均为 `0`，捆绑臂在下一排序键初始梯度方差上更小（`19/576` vs `13/384`）而排在前面；捆绑优先不代表单组件臂没有独立收益，报告保留全部单组件对照与 `bundled_change_note`。
- **静态 vs 迭代**：T5 报告明确记录“静态最优是有限线性目标的精确最佳顶点；达到它是优化结果，不是其为 Bayes act 的推论”。主例中 self-inclusive 精确终态静态奖励差 ≈`0.0605`、低置信例静态奖励最优 `correct_low` 但并非迭代可达；这限制任何把静态最优当作训练保证的叙述。
- **T5 形式化边界**：`proofs/Frontier/Audit/PolicyOptimization.lean` 证明 9 条有限策略更新定理（质量保持、非负、一步目标增益、未裁剪增益、严格增益、恒定奖励零梯度、零梯度驻点），复用 5 条 T4 引理；**逐步精确有理数轨迹未在 Lean 中逐项形式化**，只是由独立脚本复算；有限策略空间/有限置信度网格之外的真实 LLM 训练未形式化、不能外推。

## 5. Lean4 证据、公理依赖与独立精确复算

### 5.1 Lean4 构建与公理

- 工具链：`leanprover/lean4:v4.36.0`；Mathlib rev `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`；`proofs/lakefile.toml` 固定 manifest。
- 全量 `lake build`：**成功**（本次复核 `review-fix-runs/lake-build-resume.log` 明确记录 `Build completed successfully (18308 jobs)` 与 `EXIT:0`；此前中断的首轮日志 `lake-build.log` 不作为成功证据）。
- 源码静态检查：`proofs/Frontier` 与 `proofs/Frontier.lean` 中无 `sorry`、`admit`、`native_decide`，无新增 `axiom` 声明；共 28 个叶子模块（`Frontier.lean` 导入 28 个模块），定理声明总计 238 条。`proofs/README.md` 已按实际计数同步为 28 个叶子模块、238 条定理、完整模块表与导入方向（含 `Audit/JointPolicy`、`Audit/RewardComparison`、`Audit/PolicyOptimization` 及 T2/T3/T5 网格模块），并如实注明 `Audit/PolicyOptimization`、`Grid/Params`、`Layers/Prob`、`Layers/Protocol` 直接 import `Mathlib`。
- `#print axioms` 探针覆盖包内**全部 238 条定理声明**（`review-fix-runs/all-axioms.txt`）：204 条仅依赖 `[propext, Classical.choice, Quot.sound]`，2 条依赖 `[propext, Quot.sound]`，14 条仅依赖 `[propext]`，18 条不依赖任何公理；无 `sorryAx`、无自定义公理。T1–T5 公开定理测试也通过同一检查。主要定理名称：
  - T1：`audit_cond_brier_risk_decomp`、`audit_det_verifier_cond_brier_zero`、`audit_paper_reward_cond_decomp`、`audit_marginal_not_conditional_counterexample`、`grid_t1_*`；
  - T2：`audit_expectation_fine_conditional_mean`、`audit_joint_bayes_second_moment_eq_variance_add_accuracy_sq`、`audit_joint_bayes_gap_eq_variance_sub_marginal_bernoulli_variance`、`audit_deterministic_bayes_value_eq_accuracy`、`audit_deterministic_joint_optimum_preserves_accuracy`、`grid_t2_*`；
  - T3：`audit_brier_extra_weight_static_low_rate_reversal`、`audit_brier_extra_weight_one_low_rate_witness`、`grid_t3_brier_extra_weight_inversion`；
  - T4：`audit_self_inclusive_scaling`、`audit_loo_unbiased`、`audit_scale_compensated_bias`、`audit_weighted_baseline_unbiased_iff`、`audit_weighted_baseline_unbiased_of_cross_zero`、`audit_rao_blackwell_variance_drop`、`audit_rao_blackwell_variance_nonincreasing`、`audit_zero_variance_group_no_signal`、`grid_t4_*`；
  - T5：`policy_sum_target_eq_zero`、`policy_update_sum_one`、`policy_update_nonnegative`、`policy_update_objective_gain`、`policy_update_gain_of_unclipped`、`policy_update_gain_nonnegative`、`policy_update_gain_strict_of_target_ne_zero`、`policy_target_zero_of_constant_reward`、`policy_update_stationary_of_zero_gradient`。
- **未形式化边界**：网格 `decide` 证明只裁决声明网格（不能替代连续全称定理）；T5 逐步有理数轨迹由独立脚本复算、未在 Lean 逐步形式化；真实 LLM 策略空间、真实 log-prob/mask 与论文实验轨迹未形式化；`proofs/README.md` 已同步 238 条定理、逐模块公理集合与上述实际计数。TeX 文稿未同步 T2–T5 新定理标签。

### 5.2 独立精确有理数复算

独立脚本不导入项目代码（`scripts/recompute_information_witness.py`、`scripts/recompute_joint_policy.py`、`scripts/recompute_estimator_study.py`、`scripts/recompute_policy_optimization.py`）；测试通过 `tests/recompute_dependencies.py` 的 AST 导入闭包审计（`tests/audit/test_recompute_independence.py` 及各区测试）验证，不再使用字符串匹配。T3 独立复算自行确认 T2 缺陷、独立推导候选列表与来源/决定、核对声明扩展与排除项，并对候选推导做篡改检测；精确有理数路径与输出数值仍由各独立脚本复算。本次复核对 **20 个可审计声明**逐一运行统一 CLI，再对其中 **16 个 T1–T5 声明**逐一运行独立复算（输出在 `review-fix-runs/cli-all/` 与 `recompute-all/`），全部 `status = match`、`mismatches = []`；T2/T3 另加 `--rediscover`。CLI 的无反驳证据门返回 0，T2/T3 反例返回 1（包含确定性控制例），声明解析错误返回 2；T6 四个声明返回 0。另对 T1–T5 各构造一个篡改报告，独立复算全部返回 1、`status = mismatch`（`review-fix-runs/tamper-all/`）。对应输入/输出哈希保留在各报告；无轨迹输入时 `input_sha256 = null`。

## 6. 失败配置、负结果与保留/放弃/新增性质

### 6.1 失败配置与负结果

- T3：logarithmic 端点无界且低正确率反转；spherical 与所有 `brier_extra` 权重仍出现联合奖励最优降低正确率；较大权重在低正确率区域使“确定答错”优于诚实报告；双峰不是概率型 proper reward 的修复，而且其判定型目标不同。以上候选均为 **eliminate**，只有 `paper_code` 保留为基线。
- T4：`t4-det-zero-variance` 与 `t4-stochastic-latent` 因零方差/零期望梯度判为 `insufficient_signal`，没有首选估计器；`K/(K-1)` 尺度补偿在多个例子中产生零信号；weighted_confidence 引入负偏差并放大方差。
- T5：低置信例全部臂退化为 `low_confidence_degenerate`；主例尺度补偿在 step 0 零期望梯度；零梯度例在静态最优处所有臂零梯度、无首选臂；6 个 brier 奖励臂被列为 adverse reward arms。
- 早期候选命题被否定：确定性 verifier 随机正确率倒置（`E[c_det²]=E[c_det]` 否定）；旧方差恒等式 `E[p_F²]-E[C]=Var(p_F)`（正确式含边际 Bernoulli 方差项）；“单次 Brier 有偏/Brier 不 proper/代码奖励目标不同”。
- 真实材料：未发现未聚合训练轨迹；W&B 匿名内容未核实；论文配置与固定 commit 存在差异（如 Math 训练 epoch 论文 1 vs YAML 0.5/HF `max_steps=208`、warmup 0.1 vs 0.20、Big-Math 15k vs 30k），这些差异记录在一手资料，T6 未重训复现。

### 6.2 保留 / 放弃 / 新增性质

- **保留**：论文 Brier 项 fixed-`F` properness 与边际校准不变；确定性 verifier 完整报告状态下所有严格 proper 候选的正确率排序不变（`E[c_det²]=E[c_det]`）；同一冻结原子无换样本；估计器无偏条件与零梯度刻画（#57 既有边界）保持。
- **放弃**：strict properness ⇒ 跨联合策略边际正确率排序；spherical 有界性 ⇒ 低正确率单调性；更大 Brier 权重不改变静态联合排序；双峰可作为概率型 proper reward 替代；self-inclusive 无偏误读；旧第二矩恒等式。
- **新增（本 spec #125 T1–T5）**：信息状态分层纪律与条件化反例；T2 跨策略正确率倒排见证与确定性 verifier 正结果；T3 同冻结原子 10 候选对照；T4 冻结 rollout 估计器对照（LOO、Rao–Blackwell 精确置信度期望、加权基线条件）；T5 有限策略精确迭代/静态最优对照与零梯度/退化标记；T6 真实材料证据门（`insufficient_evidence`，逐字段降级）与最终审计报告。

## 7. 未证明 / 未实测项、真实材料边界与用户决策

### 7.1 未证明 / 未实测

1. 有限样本、非平稳策略梯度训练能否达到联合总体最优；T5 静态最优不是迭代可达性的证明。
2. 真实 LLM 训练 rollout 分布、log-prob、mask、reward components 与逐题分组；因此反例机制在论文实验中的发生频率与冻结 actor 梯度复算均为 `insufficient_evidence`。
3. 任意连续严格 proper scoring rule 的全分类（T3 仅测有界/无界代表性候选）。
4. 精确置信度期望（Rao–Blackwell）在真实 LLM 上的枚举成本/可适用性；T4 仅在有限支持上展示收益。
5. 双峰判定型目标与概率型目标的用户价值比较；A2 校准辅助损失/全链训练原型（#79/#86/#124）未在本票实现或训练。
6. 论文一手配置差异对论文数字的影响；W&B 采样表格是否可公开访问（未核实）。
7. 官方真实材料的频率与冻结 actor 梯度实测路径仍**未实测**——因为仓库外与环境内均无满足 9 字段的未聚合真实训练轨迹输入，官方声明仍只输出 `insufficient_evidence` 与 `input_sha256 = null`。显式轨迹输入路径**已实现**：命令读取并校验声明中的 `trajectory_inputs`，完整时精确实算倒置频率与冻结 actor score 代理梯度，缺字段时逐字段降级并列出缺失项；仓库内 witness 夹具已验证完整、缺 `logprob`/`mask`、缺 `confidence` 三条分支（`trajectory_input_kind = witness`，不冒充官方数据）。无模型参数 Jacobian，因此不是真实参数梯度实测。

### 7.2 用户价值决策（单列，不是实验结论）

- **概率型 vs 判定型置信度目标**：论文 Brier/双峰选择是产品目标选择，不是实验证明谁“更正确”。
- **准确率—校准权重**：是否接受以提高准确率/正确率排序为代价的校准退化，或反之以校准为主；T3/T4 的偏差—方差—正确率比较不能替用户定权重。
- **弃答偏好**：低置信报告/确定答错的惩罚强度、是否允许弃答及如何计入准确率/奖励，属于价值与协议选择。
- **ADR 修订**：ADR-0001（打分段纯推理）是否在后续原型中改为打分段进梯度、ADR-0007 双峰臂是否扩大范围、奖励形状是否变更 ADR-0002，均留待用户决定；本票不改任何 ADR。

## 8. 相对 #57、#79/#86、#124 的增量与 ADR/生产不变声明

- **相对 #57**：本票不重复宣称 #57 的估计器/机制层定理清单（单步、单组闭式量、符号纪律）；新增的是 T1 信息状态审计、T2 跨策略联合桥梁反例、T3 由确认缺陷推导的候选奖励形状对照、T4 冻结 rollout 估计器对照、T5 有限策略优化与静态/迭代及捆绑/单组件区分，以及 T6 真实材料证据门与显式轨迹材料路径（官方材料仍缺失）。`GLOSSARY.md` 新增研究审计术语（冻结 rollout、self-inclusive 组均值、LOO、尺度补偿、加权 baseline、Rao–Blackwell 化、零信号，以及统一研究审计命令、确定性精确枚举、候选推导、精确有理数路径、显式轨迹输入、字段能力降级、倒置频率、冻结 actor score 代理梯度、捆绑改动、单组件对照臂）。
- **相对 #79/#86**：本票不重复其组内 AUROC/置信度尺度诊断与 A2 零 GPU 原型结论；不把 A2 校准损失当作已训练事实；本票的估计器修改建议属于单步估计器层，尚未落地生产或训练验证。
- **相对 #124**：本票不实现全链训练、按需置信度或轨迹接线，也不推翻/修改 ADR-0001 冲突的原型范围；不产生真实训练证据；只把真实材料是否存在、字段完整性及证据能力降级审计清楚，并给出有限原型下的首选方向建议。
- **ADR/生产不变**：ADR-0001、ADR-0002、ADR-0007 未修改；生产 `RewardEntry`、默认配置、训练路径与生产脚本未修改（本票只新增研究审计核心/适配器、统一 CLI、示例声明、测试与本报告）。`proofs/` 的 Lean 数学证明未改写，仅同步 `proofs/README.md` 的计数、模块表与导入方向；`docs/wiki/research/ticket-2-joint-policy.md` 的命令入口同步为统一 CLI。父 spec #125 保持打开；未 push/建 PR/发布 Release/关闭 issue。

## 9. 首选方向与复现入口

**首选方向：保留奖励并修改估计器**（四项候选中的唯一选择；有限原型结论，不声称真实 LLM 训练/论文实验已被解释）。

决定性观察汇总：奖励侧 fixed-`F` properness 与确定性 verifier 完整信息正确率排序被证明且无候选形状能修复跨策略倒排（T2/T3）；估计器侧 self-inclusive 偏差、LOO 无偏与 Rao–Blackwell 方差下降被 Lean/精确复算证实，并在 T5 有限策略优化中 `paper_leave_one_out_exact_expectation` 取得比 self-inclusive 更高的精确终态目标与准确率（T4/T5）。因此优先保留论文奖励形状，先修改估计器（LOO 基线；在枚举成本可接受时使用精确置信度期望），同时继续保留静态最优≠迭代可达、零梯度/退化监控与真实材料证据门；若未来获得完整真实轨迹，再按 `insufficient_evidence` 降级项重新评估。

复现命令（完整清单与校验和见仓库外 `release-spec-125/manifest.json`）：

```bash
python scripts/audit_information_state.py --input examples/audit/real-material-spec125.json --output /path/outside/report.json
python scripts/audit_information_state.py --input examples/audit/det-verifier-minimal.json --output /path/outside/t1.json
python scripts/audit_information_state.py --input examples/audit/joint-policy-stochastic-inversion.json --output /path/outside/t2.json
python scripts/audit_information_state.py --input examples/audit/reward-comparison-study.json --output /path/outside/t3.json --reward-comparison
python scripts/audit_information_state.py --input examples/audit/real-material-witness-complete.json --output /path/outside/t6-witness-complete.json
python scripts/audit_information_state.py --input examples/audit/real-material-witness-degraded.json --output /path/outside/t6-witness-degraded.json
python scripts/audit_information_state.py --input examples/audit/real-material-witness-no-confidence.json --output /path/outside/t6-witness-no-confidence.json
python scripts/audit_information_state.py --input examples/audit/t4-det-rao-blackwell.json --output /path/outside/t4.json
python scripts/audit_information_state.py --input examples/audit/policy-optimization-main.json --output /path/outside/t5.json
# 独立复算脚本（均不导入项目代码）：
python scripts/recompute_information_witness.py --input examples/audit/det-verifier-minimal.json --report /path/outside/t1.json
python scripts/recompute_joint_policy.py --input examples/audit/joint-policy-stochastic-inversion.json --report /path/outside/t2.json --rediscover
python scripts/recompute_joint_policy.py --input examples/audit/reward-comparison-study.json --report /path/outside/t3.json --reward-comparison
python scripts/recompute_estimator_study.py --input examples/audit/t4-det-rao-blackwell.json --report /path/outside/t4.json
python scripts/recompute_policy_optimization.py --input examples/audit/policy-optimization-main.json --report /path/outside/t5.json
```

验证结果（本次评审修复复核实测）：`uv run pytest -q` 全量 **861 passed**（`review-fix-runs/pytest-full-final.txt`）；全量 `lake build` **18308 jobs 成功，EXIT 0**，生成 29 个 `.olean`（`lake-build-resume.log`）；238 条定理逐条 `#print axioms` 探针 **EXIT 0**，无 `sorryAx` 或自定义公理（`all-axioms.txt`），源码禁止词扫描无命中（`lean-forbidden.txt`）。20 个统一 CLI 声明、16 个 T1–T5 独立复算与 5 个篡改检测的运行结果分别保存在 `review-fix-runs/cli-all/`、`recompute-all/`、`tamper-all/`；官方真实材料仍返回 `insufficient_evidence`、`input_sha256=null`，完整 witness 返回 `measured`、频率 `1/2`、score 代理梯度 `3/32`，两条降级 witness 返回 `partially_measured`。本报告不发布 GitHub Release、不推送或创建 PR；未验证的官方真实训练轨迹与模型参数 Jacobian 不记为通过。

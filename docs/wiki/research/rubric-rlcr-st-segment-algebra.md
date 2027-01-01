# rubric-rlcr-st 分段训练代数的主张—定理记录

本记录界定 ADR-0008 的有限代数结论。生产对象是
`cygnus/reward/segment_training.py` 的均值中心化、
`cygnus/adapters/dual_segment_training.py` 的分段行与无效段掩码，以及
`cygnus/adapters/segment_actor.py` 的共享 mini-batch 分母和联合目标。全部 Lean 声明位于
`proofs/Frontier/Audit/SegmentTraining.lean`；固定 checkpoint 提示对照的有限报告规则另列 ST-C13–ST-C19，位于
`proofs/Frontier/Audit/PromptComparison.lean`。

## 形式化范围

每条有限 `SegmentRow` 包含有理数奖励、有限 token 贡献和二元掩码。`segmentAdvantage`
在已经分离的组内计算奖励减组均值，不除标准差，与
`algorithm.norm_adv_by_std_in_grpo=false` 对应。`segmentJoint` 分别用两段的有效 token
总数作分母，再加权相加。

这些定义是理想化的有限有理数代数：token 值是任意 surrogate contribution，不是神经
网络 log-ratio 的自动微分模型。Lean 没有断言 PPO 无偏性、浮点等价、可微性、Ray/TQ
调度、FSDP 实现正确性或训练效果。生产源码接线由
`docs/agents/requirement-to-runtime-trace.md` 记录；真实运行时仍须按 #150 验收。

## 主张与定理

| claim_id | 陈述与范围 | Lean 对应物 | 前提与实现差异 | 状态与证据 |
| --- | --- | --- | --- | --- |
| ST-C01 | 对任意有限有理奖励列表，逐项减同一常数后的和等于原和减列表长度乘该常数。 | `Frontier.segment_centered_sum` | 纯有限列表代数；是中心化总和的辅助引理，不是 GRPO 性质本身。 | `proved`；proof scope 与公理探针。 |
| ST-C02 | 任意非空、已分离段的有限组，其奖励减组均值后的 advantage 总和恰为零。 | `Frontier.segment_advantage_sum_zero` | 组非空；组内奖励已确定；无标准差归一化。对应 `GrpoAdvantageEstimator`，不证明真实 TQ 分组。 | `proved`；同上。 |
| ST-C03 | 任意奖励和有限 token 列表在全零掩码下的 masked token 分子恰为零。 | `Frontier.segment_zero_mask_no_token_contribution` | token 与等长全 false 掩码逐项相乘；对应无效 scoring 的零 `loss_mask`。 | `proved`；同上。 |
| ST-C04 | 全零掩码不改变行的奖励值，因此无效段仍可进入组奖励统计。 | `Frontier.segment_zero_mask_retains_reward` | 只陈述结构字段保留；不推断解析、诊断或真实框架保留行为。 | `proved`；无公理。 |
| ST-C05 | 主臂 `λ=1` 时，联合目标严格等于 `L_solve + L_scoring`，两段各有有效 token 分母。 | `Frontier.segment_joint_main_arm` | 有限有理算术；分母为零时 Lean 的除法约定不表示生产训练有效。生产 adapter 对零分母使用 1，分子为零，见 ST-C06。 | `proved`；proof scope 与公理探针。 |
| ST-C06 | 若一组所有行的掩码都与各自 token 等长且全 false，则该组 token 分子和有效 token 分母都为零。 | `Frontier.segment_invalid_group_zero_loss` | 全称条件只覆盖全无效组；结合生产 `max(1, denominator)` 得到零损失项，Lean 定理本身不包含这个保护规则。 | `proved`；同上。 |
| ST-C07 | 拼接两个有限 micro-batch 后，masked token 分子等于两个分子之和。 | `Frontier.segment_microbatch_numerator_concat` | 有限列表求和；不建模张量布局、DP 通信或梯度累加。 | `proved`；同上。 |
| ST-C08 | 对任意公共有理分母，两个 micro-batch 分别除以该分母再相加，等于拼接后的总和除以该分母。 | `Frontier.segment_microbatch_token_mean_invariant` | 分母是同一显式值；允许 Lean 的零除约定，不声称不同分母可交换。 | `proved`；同上。 |
| ST-C09 | 生产 adapter 的具体 worked example 为 `-(18/8) + -(9/3) = -21/4`。 | `Frontier.segment_joint_worked_example` | 仅裁决这个有限数值例；不是一般训练增益结论。 | `proved`；同上。 |
| ST-C10 | 将另一奖励为 0 的行混入奖励 `{2,0}` 的组，会改变奖励 2 行的中心化 advantage；混组不是无害实现细节。 | `Frontier.segment_mixed_group_counterexample` | 是显式三行有限反例，不反驳所有可能混组配置，也不证明真实框架一定混组。 | `refuted`（“任意混组保持 advantage”）；proof scope 与公理探针。 |
| ST-C11 | 若联合平方和是两段本地平方和之和除以 DP 大小，则乘以该 DP 大小恢复到本地求和口径。 | `Frontier.segment_gradient_dp_square_scale` | 只刻画观察器采用的均方缩放恒等式；不声称 DTensor 规约、FSDP2 gradient sync 或真实范数已经验证。 | `proved`；固定 toolchain 编译与 `#print axioms`。 |
| ST-C12 | 等长有限向量在逐坐标 solve/scoring 支持不相交时，联合梯度平方和等于两段平方和之和。 | `Frontier.segment_disjoint_gradient_square_sum` | 全称条件覆盖等长列表和不相交支持；一般共享参数有交叉项，不能据此把两个范数直接相加。 | `proved`；同上。 |
| ST-C13 | 若旧、新提示各自的目标值都等于同一保存解题段的 outcome，则两个目标值相同。 | `Frontier.prompt_pair_shared_outcome` | 仅配对身份等式；不证明 HTTP 请求、judger 或生成器实际复用。 | `proved`；`test_frontier_prompt_comparison.py` 构建与公理探针。 |
| ST-C14 | 当有效数不超过尝试数时，有效数与失败数之和等于尝试数。 | `Frontier.prompt_parse_partition` | 自然数分区；解析失败的置信度不进入校准，不由本定理生成任何经验数值。 | `proved`；同上。 |
| ST-C15 | 非空样本、正分母且分子小于分母时，线性插值索引定义中的零基整数索引严格小于样本数。 | `Frontier.prompt_quantile_index_lt` | 仅证明索引边界，辅助引理；不断言 tokenizer 长度或真实响应分布。 | `proved`；同上。 |
| ST-C16 | 三项回归均为零时，预先声明的复评析取不成立。 | `Frontier.prompt_no_regression_does_not_trigger` | 阈值固定为 parse/AUROC 0.10、Brier 0.05；不是统计显著性或最优性判断。 | `proved`；同上。 |
| ST-C17 | 解析率回归超过 0.10 单独足以触发人工复评。 | `Frontier.prompt_parse_regression_triggers` | 其他两项按零输入，仅说明析取结构。 | `proved`；同上。 |
| ST-C18 | Brier 回归超过 0.05 单独足以触发人工复评。 | `Frontier.prompt_brier_regression_triggers` | 其他两项按零输入，仅说明析取结构。 | `proved`；同上。 |
| ST-C19 | AUROC 回归超过 0.10 单独足以触发人工复评。 | `Frontier.prompt_auroc_regression_triggers` | 其他两项按零输入，仅说明析取结构。 | `proved`；同上。 |

> **Superseded（2027-01-01，#276 / #283）**：ST-C09（`Frontier.segment_joint_worked_example`）与
> ST-C10（`Frontier.segment_mixed_group_counterexample`）的 Lean 声明已作为未绑定定理移除，
> 不再属于形式化承诺范围；这两项主张的边界改由 Python 测试与文档声明。ST-C13–ST-C19 的证据
> 所引 `tests/audit/test_frontier_prompt_comparison.py` 与下文 `tests/audit/test_frontier_segment_training.py`
> 同批删除，保留下来的定理改由 `@check` 声明的 pytest 节点提供一致性证据。上文原始记录保留不改写。

## 验证与未覆盖主张

当前 revision 在新增 ST-C11/ST-C12 后实际运行了
`scripts/validate.py --scope proof`，检查通过（退出码 0）；该 facade 只汇总状态，具体
pytest 数量与耗时没有写入其输出，因此此处不沿用初版的 14 个测试或 509.57 秒作为本次
结果。`tests/audit/test_frontier_segment_training.py` 对 12 条公开声明逐条执行
`#print axioms`；依赖只能是 `propext`、`Classical.choice`、`Quot.sound` 的子集，
其中 ST-C04 不依赖任何公理。当时统计为 263 条定理（174 条主陈述、
30 条 `_rat`、59 条辅助引理）、31 个叶子模块和 84 个 TeX 标签。

> **Superseded（2027-01-01，#276 / #283）**：上述 `tests/audit/test_frontier_segment_training.py`、
> 263 条定理、31 个叶子模块与 84 个 TeX 标签的统计属于 2026-12 revision；未绑定定理、Lean pytest
> 与 TeX 已随 #276 / #283 移除，定理包只保留 13 个模块的 55 条 `@check` 绑定定理。

以下保持 `empirical` / pending，不能由上述代数推出：完成 TQ rollout 的真实展开顺序、
两段的 old logprob 重算与 PPO ratio/clip、原 verl GRPO 的实际分组和写回、跨 DP 分母、
共享 actor 权重更新、per-segment gradient 或非零优势比例、长序列与全零掩码的框架行为，
以及 held-out AUROC/Brier/ECE 和同预算训练效果。本地真实 torch/TensorDict 测试只覆盖
Cygnus adapter 的数值和边界，不声称执行过 patched Ray/TQ/FSDP 训练。

## 固定 checkpoint 提示对照的额外边界

ST-C13–ST-C19 只覆盖共享 outcome、解析计数、长度索引与复评触发规则。证据引用率是
`lexical-proxy-v1` 的句级重叠代理；重新求解率只在打分段出现新 `<answer>` 时有定义，
无该标签时保留 undefined，不能解释为“没有重新求解”。这些词法代理没有语义正确性的
Lean 定理。真实 AUROC/Brier、格式退化、提示保留或人工复评仍是 #145 的 empirical 结果；
本地产物、fake generator 和 Lean 定理均不能给出该结论。

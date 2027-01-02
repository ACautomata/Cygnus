# T2 联合策略桥梁：证明、反例与保留边界

工单 #127，父 spec #125。本文只交付联合策略反证，不给出 #131 的最终改进推荐。

> **Superseded（2027-01-01，#276 / #283）**：本文引用的 `proofs/Frontier/Audit/JointPolicy.lean` 及
> `audit_joint_*`、`audit_deterministic_*`、`audit_expectation_fine_conditional_mean` 等声明已作为未绑定
> 定理删除，不再属于形式化承诺范围；下表「已证明」为当时历史证据，本片主张的边界改由 Python 测试与文档
> 声明。保留的 `audit_paper_reward_cond_decomp` 仍在 `proofs/Frontier/Audit/InformationState.lean`。
> 原始记录保留不改写。

## 一手命题与 steelman

RLCR 原文 `iclr2026_conference.tex` L216 主张输出 `(y,q)` 同时最大化最可能正确答案与校准置信度。Theorem 1（L387–413）实际固定候选答案 `y` 与外生 `p_y`：其证明 L1398–1413 先把不依赖 `q` 的正确性项移出 `argmax_q`，再用 Brier properness 得 `q=p_y`；L1488–1491 在逐点 `p_y` 比较中使用 `W(p)=p²`。脚注 L405–407 明确说，生成答案后的客观对错已确定，`p_y` 至多是信息/计算受限预测者的主观不确定性。

最强解释不是替论文补一个跨层恒等式，而是显式分开：

- `G`：答题前信息，如题目与生成前隐藏上下文；
- `F`：报告置信度时的信息，含解题段与分析，`Q` 对 `F` 可测；
- `p_G=P(C=1|G)` 与 `p_F=P(C=1|F)`；
- 确定性 verifier 下 `C=c_det(F)∈{0,1}`；随机潜在正确性下 `C|F∼Bernoulli(p_F)`。二者不能共享一个无下标 `p`。

格式有效时，本文数值使用官方代码主奖励 `R_code=1+R_Eq8/2`，其中 `R_Eq8=C-(Q-C)²`。这不改变 Bayes act，也不是把 Brier properness 当成批评对象。

## 三种声明与桥梁状态

| 声明/桥梁 | 状态 | 精确边界 |
|---|---|---|
| 固定 `F` 风险最优：`Q=p_F` 唯一最大化报告奖励 | 已证明 | 复用 T1 `audit_paper_reward_cond_decomp` 与 #57 Bayes act；Lean `audit_joint_bayes_second_moment_eq_variance_add_accuracy_sq` 与 `audit_joint_bayes_gap_eq_variance_sub_marginal_bernoulli_variance` 给出跨层二阶矩和值差。 |
| 边际最优 `q=E[p_F|G]` 蕴含 `F` 条件最优 | 显式反例 | 确定性 verifier 见证：共享答案的边际 `q=1/2` 得 `9/8`，完整信息 `q=1,0` 得 `5/4`。 |
| 完整 `F` 的确定性 verifier 联合最优保持正确率 | 已证明 | `p_F=c_det`，所以 `E[p_F²]=E[C]`；`audit_deterministic_bayes_value_eq_accuracy` 给出逐策略恒等式，`audit_deterministic_joint_optimum_preserves_accuracy` 进一步证明两个候选联合策略的 Bayes value 排序蕴含正确率排序。 |
| 随机潜在正确性的跨策略联合最优保持正确率 | 显式反例 | `E[p_F²]=Var(p_F|G)+E[C|G]²`；更高条件方差可压倒更低正确率。 |
| 有限样本、非平稳策略梯度训练达到上述总体最优 | 未解决 | 本片没有训练可达性、收敛率或真实 LLM 轨迹证据；静态最优不能替代训练可达性。 |

## 关键恒等式的自然语言证明

令 `m(F)=E[C|F]`。对每个有限报告状态 `f`，条件均值定义给出
`P(F=f)m(f)=Σ_{ω:F(ω)=f}P(ω)C(ω)`。对所有 `f` 求和即得 `E[C]=E[m(F)]`。这正是 Lean 的 `audit_expectation_fine_conditional_mean`；证明按 fiber 分组求和，不需要独立性，也不需要一个额外的粗细状态相容假设。

于是由方差的二阶矩形式：

`E[m(F)²] = Var(m(F)) + E[m(F)]² = Var(m(F)) + E[C]²`。

若显式保留答题前状态 `G`，同一推导在 `G` 的每个正概率 fiber 内给出 `E[m(F)²|G]=Var(m(F)|G)+E[C|G]²`。这就是 `audit_joint_bayes_second_moment_eq_variance_add_accuracy_sq` 的内容。进一步减去正确率时，必须保留边际 Bernoulli 方差项：

`E[m(F)²]-E[C] = Var(m(F))-E[C](1-E[C])`。

这是 `audit_joint_bayes_gap_eq_variance_sub_marginal_bernoulli_variance`。最初尝试把差值直接写成 `Var(m(F))` 被 Lean 目标状态和数值反例共同否定；正确解释是条件均值之间的方差改变二阶矩，而不是 Brier properness 失效。

确定性 verifier 下，完整报告状态决定 `C=c_det(F)`，且 `c_det(F)∈{0,1}`。逐点有 `c_det(F)²=c_det(F)`，故 `E[m(F)²]=E[C]`。对任意两个候选联合策略分别应用该恒等式，再由实数顺序传递，Bayes value 较大的候选必有至少同样大的期望正确率。这是 `audit_deterministic_bayes_value_eq_accuracy` 与 `audit_deterministic_joint_optimum_preserves_accuracy` 的证明路径。

## 两条可手算见证

### 确定性 verifier：边际不是条件

两题各占 `1/2`，都产生答案文本 `shared`；exact match 分别给出 `C=1,0`。完整信息状态是 `(x1,shared)` 与 `(x2,shared)`，因此条件报告为 `(1,0)`，总奖励 `(3/2+1)/2=5/4`。若只允许 `Q` 依赖答案文本 `shared`，组内正确率是 `1/2`，最优 `q=1/2`，奖励 `9/8`。完整分布与最优报告如下：

| 原子 | prompt | 答案 | 报告状态 | 概率 | `C` | `q*` | Eq8 | 代码奖励 |
|---|---|---|---|---:|---:|---:|---:|---:|
| `x1-shared` | `x1` | `shared` | `(x1,shared)` | `1/2` | `1` | `1` | `1` | `3/2` |
| `x2-shared` | `x2` | `shared` | `(x2,shared)` | `1/2` | `0` | `0` | `0` | `1` |

删除任一正概率状态就消除跨层差异，所以两个正概率原子已最小。

这不是“Brier 在确定性 verifier 下不 proper”：在完整信息状态上，`q=C` 正是零条件风险的 Bayes act。

### 随机潜在正确性：方差可逆转正确率

A 在答题前的正确率为 `2/5`，后续信息状态以 `3/5,2/5` 给出 `p_F=0,1`；B 的后续正确率恒为 `1/2`。各自最优报告是 `(0,1)` 与 `(1/2)`：

- A：`1+(3/5·0²+2/5·1²)/2=6/5`，正确率 `2/5`；`Var(p_F)=6/25`，且 `6/25+(2/5)²=2/5`；
- B：`1+(1/2)²/2=9/8`，正确率 `1/2`；`Var(p_F)=0`，且 `0+(1/2)²=1/4`。

A 的正确率比 B 低 `1/10`，其二阶矩却高 `2/5-1/4=3/20`，所以联合奖励高 `(3/20)/2=3/40`。这给出完整且可手算的方差—正确率权衡。

完整 outcome 分布（零概率补集也列出）：

| 候选策略/原子 | 报告状态 | 概率 | `p_F` | `C` | `q*` | Eq8 | 代码奖励 |
|---|---|---:|---:|---:|---:|---:|---:|
| A / `a0-correct` | `a0` | `0` | `0` | `1` | `0` | `0` | `1` |
| A / `a0-wrong` | `a0` | `3/10` | `0` | `0` | `0` | `0` | `1` |
| A / `a1-correct` | `a1` | `1/5` | `1` | `1` | `1` | `1` | `3/2` |
| A / `a1-wrong` | `a1` | `0` | `1` | `0` | `1` | `-1` | `1/2` |
| B / `b-correct` | `b0` | `1/4` | `1/2` | `1` | `1/2` | `3/4` | `11/8` |
| B / `b-wrong` | `b0` | `1/4` | `1/2` | `0` | `1/2` | `-1/4` | `7/8` |

各候选策略先在其内部归一化：A 的两状态权重是 `3/5,2/5`，B 的两 outcome 权重各 `1/2`。每个状态 `q*=p_F`，每个原子的 Eq8 为 `C-(q*-C)²`，代码奖励为 `1+Eq8/2`。因此 `6/5>9/8` 但 `2/5<1/2`。该反例必须保留两个不同后续 `p_F` 才能产生正方差；两个候选答案也不能再删。

它否定的是把后续信息状态 `p_F` 当固定逐点 `p_y`、再跨策略比较 `W(p)` 的外推，不是 Theorem 1 的证明错误。若 `p_y` 始终是答题前固定的外生标量，则 `W(p)=p²` 的正确性排序仍成立。

## 保留的否定与分类

- **Brier 不 proper**：否定。固定状态的 Bayes act 是 `p_F`。
- **单次 Brier score 对条件风险有偏**：否定。期望恒等式直接成立。
- **代码奖励目标与 Eq8 不同**：否定。格式有效时为正仿射 `1+Eq8/2`。
- **self-inclusive/LOO 估计器推翻 properness**：否定。估计器问题属于 #57，本片不重复宣称。
- **确定性 verifier 也会产生随机正确率倒置**：否定。完整报告状态下 `c_det²=c_det`。
- **Bayes 二阶矩减正确率等于条件方差**：否定。正确公式还含 `E[C]²` 与减去正确率时的边际 Bernoulli 方差项。
- **双峰奖励证明概率型目标错误**：范畴错误。它是判定型置信度的不同产品目标。
- 成立批评归类为**定理适用范围的过度外推**，不是定理证明错误、估计器缺陷或价值取舍。

## 三条复现路径

```bash
python scripts/audit_information_state.py \
  --input examples/audit/joint-policy-det-counterexample.json \
  --output /path/outside/repo/det.json
python scripts/audit_information_state.py \
  --input examples/audit/joint-policy-stochastic-inversion.json \
  --output /path/outside/repo/stochastic.json
python scripts/recompute_joint_policy.py \
  --input examples/audit/joint-policy-stochastic-inversion.json \
  --report /path/outside/repo/stochastic.json --rediscover
python scripts/recompute_joint_policy.py \
  --input examples/audit/joint-policy-det-counterexample.json \
  --report /path/outside/repo/det.json --rediscover
```

反例使命令返回 1，并写出完整报告；非法跨层声明返回 2，不自动补 `p`。统一研究审计命令 `scripts/audit_information_state.py` 同时承载 T1–T6 各模式；T3 在同一命令中通过声明里的 `reward_comparison` 块或 `--reward-comparison` 运行。独立程序不导入项目代码（依赖由 AST 导入审计测试验证），自行从完整有限 outcome 分布求条件率、枚举置信度，并在小有理数网格独立搜索随机排序倒置，同时枚举最小确定性共享答案反例；两种搜索均输出完整见证。

Lean 4.36 的证明位于 `Frontier/Audit/JointPolicy.lean` 与 `Frontier/Grid/JointPolicyGrid.lean`。`audit_deterministic_joint_optimum_preserves_accuracy` 对同一有限结果空间上的两个候选联合策略，直接由各自 `E[c_det²]=E[c_det]` 推出 Bayes value 排序蕴含正确率排序。最终串行 `lake build` 通过（18298 jobs）；完整 pytest 为 801 passed。构建与 `#print axioms` 输出保存在仓库外 `cygnus-spec125-notes/t2-runs/`。六个公开 T2 定理均仅依赖 `propext`、`Classical.choice`、`Quot.sound`，没有 `sorryAx`；源码不使用 sorry、admit、native_decide 或新增公理。

## 未解决

真实论文 rollout 的原始联合分布与训练 log-prob 不足，不能声称合成反例解释论文实验现象。本片也没有有限样本优化实验、真实训练可达性证明，或奖励/估计器改进选择。

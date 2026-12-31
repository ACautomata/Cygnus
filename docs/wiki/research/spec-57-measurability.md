# spec #57 可测性表（ticket #64）

本表把 spec #57 的测量前提逐行落到服务器上已保存的运行产物，只使用现有离线入口。
没有新增运行时通路、没有启动训练、没有修改 `cygnus/`、`configs/`、`scripts/`，也没有用
合成值、重采样或均值重建替代缺失数据。

## 1. 固定对象与采集环境

- 源码 revision：`d035c9cd46eee7af111c52914510a95e386aa104`（服务器 `/output/cygnus/src`
  的 `git log -1`；`/output` 是 `/openbayes/home` 的链接）。
- 运行名：`rubric-rlcr-20261209-051727-d035c9c`。
- 运行目录：`/input2/cygnus/rubric-rlcr-20261209-051727-d035c9c/`。
- 采集日期：2026-12-13。
- 控制面：`bayes` CLI 0.28.2，endpoint `http://211.81.52.30`。
- 容器/任务：容器 `r82fcGfIh0E`（Andromeda），任务 `v1pkuyijuknm`（WORKSPACE，
  K100-8，RUNNING，采集时已运行 5 天）。
- SSH：`ssh -p 30848 root@211.81.52.30`（由 `bayes gear info v1pkuyijuknm` 给出；
  `~/.ssh/config` 中旧的 `tju` 端口 30341 不可用）。
- 服务器 Python 需要
  `PYTHONPATH=/output/cygnus/src:/openbayes/home/cygnus/python-packages`，否则 `cygnus`
  与 `math_verify` 不在默认导入路径。
- 本表不记录任何令牌、密码或 notebook token。

**历史关系提醒。** `d035c9cd…` 不在当前 integration 分支的历史中（本地
`git merge-base --is-ancestor` 判定为非祖先）。表中的字段、入口清单与状态以服务器部署
revision 的产物为准，不能用本地较新 HEAD 的脚本字段反推服务器事实。

**采集协议事实。** `runs/hydra/.hydra/config.yaml` 记录 `trainer_mode: sync`、
`rollout_is: null`、`rollout_rs: null`、`bypass_mode: false`、rollout `temperature: 0.7`、
`CYGNUS_CONFIDENCE_SOURCE: scoring_segment`。打分段
`ScoringSegmentConfig.temperature = 0.0`（`cygnus/adapters/scoring_segment.py:36`），
每条 rollout 只做一次 greedy 打分。

## 2. 状态口径

- **有值**：现有离线入口在已保存产物上跑出数值。本文给出数值、命令与输出摘要。
- **证据不足**：产物或现有入口不足，取不到值。本文写明缺什么；不以合成值、重采样或
  均值重建替代。
- **不适用**：协议上不产生该数据。

主命令 **C1**（`summarize_reward_diagnostics.py`，只读现有 JSONL）：

```bash
cd /output/cygnus/src && PYTHONPATH=/output/cygnus/src:/openbayes/home/cygnus/python-packages \
  python3 scripts/summarize_reward_diagnostics.py \
  /input2/cygnus/rubric-rlcr-20261209-051727-d035c9c/runs/reward_diagnostics \
  /tmp/spec57-reward-summary.json
```

## 3. 可测性表

`Var(q|y)` 行中的 `|` 在表格内写作 `\|`。

| 前提 | 估计量 | 数据来源 | 命令 | 源码 revision | 运行名 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `Var(q\|y)`：同一解题文本 `y`、训练温度、多次打分 | 条件方差 `Var(q\|y)`（同 `y` 重复打分的经验方差） | `runs/reward_diagnostics/reward-diagnostics-254797.jsonl`（321,888 行、10,059 组）；打分段 `temperature = 0.0`（`cygnus/adapters/scoring_segment.py:36`），每条 rollout 只打分一次；每个 `rollout_id` 只有一行 | 确认证据不足的只读命令：`grep -nE 'temperature' /input2/cygnus/rubric-rlcr-20261209-051727-d035c9c/runs/hydra/.hydra/config.yaml`；`sed -n '30,40p' /output/cygnus/src/cygnus/adapters/scoring_segment.py`；`wc -l /input2/cygnus/rubric-rlcr-20261209-051727-d035c9c/runs/reward_diagnostics/reward-diagnostics-254797.jsonl`（无重复打分入口或产物） | `d035c9cd46eee7af111c52914510a95e386aa104` | `rubric-rlcr-20261209-051727-d035c9c` | **证据不足** |
| 贪心翻牌率代理：相邻 checkpoint 上 `(question_hash, rollout_index)` 配对 | `flipRate = #{p ∈ Pairs : q_prev(p) ≠ q_next(p)} / #Pairs`（**精确代理定义见 `proofs/README.md` 的「直接依赖项的翻牌率代理（可测定义，非 Lean 定理）」一节**） | 11 个 checkpoint 存在（`checkpoints/global_step_{50,60,…,150}`）；但诊断行没有 `question`/`question_hash`，`group_id` 是每 step 新生成的 uuid（10,048 组跨 157 step，无任何 group 跨 step），没有逐样本配对产物 | 确认证据不足的只读命令：`ls /input2/cygnus/rubric-rlcr-20261209-051727-d035c9c/checkpoints/`；`grep -nE 'question_hash\|rollout_index' /output/cygnus/src/scripts/summarize_reward_diagnostics.py`（无命中，C1 不计算该比例）；`grep -c . /input2/cygnus/rubric-rlcr-20261209-051727-d035c9c/runs/reward_diagnostics/reward-diagnostics-254797.jsonl` | `d035c9cd46eee7af111c52914510a95e386aa104` | `rubric-rlcr-20261209-051727-d035c9c` | **证据不足** |
| 解析失败率（打分段） | `reask_parse_failure_rate_before`（首次解析失败率）、`reask_parse_failure_rate_after`（重问与组内填补后的失败率）；定义见 `cygnus/adapters/verl_reward.py::_parse_failure_rates` | `reward-diagnostics-254797.jsonl`；`parse_status_counts = {success: 319685, reasked_success: 1639, imputed: 564}` | C1 | `d035c9cd46eee7af111c52914510a95e386aa104` | `rubric-rlcr-20261209-051727-d035c9c` | **有值**（总体 0.006843995 / 0.001752162；按 step 见 §4.2） |
| 重问成功率 | `reask_recovery_rate = #{reasked_success} / #{初次失败}`，其中初次失败 = `reasked_success + imputed + failed` | 同上 | C1 | `d035c9cd46eee7af111c52914510a95e386aa104` | `rubric-rlcr-20261209-051727-d035c9c` | **有值**（总体 0.743985；按 step 见 §4.2） |
| ties 与跨 outcome tie 对比例 | 同 confidence 对占比、跨 outcome（`c` 不同）tie 对占比；由逐样本 `(c, q)` 复算 | 需要 health 逐样本审计；该运行没有 `health_rollouts.jsonl`；部署 revision 不含 `report_health_evidence.py`；`grep -l "tie\|distinct" scripts/*.py` 无命中 | 确认证据不足的只读命令：`ls -l /input2/cygnus/rubric-rlcr-20261209-051727-d035c9c/runs/health_rollouts.jsonl`（不存在）；`grep -lE 'tie\|distinct' /output/cygnus/src/scripts/*.py`（无命中）；`ls /output/cygnus/src/scripts/report_health_evidence.py`（部署 revision 不存在） | `d035c9cd46eee7af111c52914510a95e386aa104` | `rubric-rlcr-20261209-051727-d035c9c` | **证据不足**（T10 二手数字见 §6，不作本表值） |
| 置信度离散化程度（分桶直方图） | `confidence_histogram`：5 个固定桶的计数 | `reward-diagnostics-254797.jsonl`；直方图见 §4.3 | C1 | `d035c9cd46eee7af111c52914510a95e386aa104` | `rubric-rlcr-20261209-051727-d035c9c` | **有值**（粗粒度，仅分桶） |
| 置信度离散化程度（不同取值个数 / 众数占比） | `#{distinct confidence}`、`mode_count / n` | C1 只输出固定分桶直方图；部署 `scripts/` 无计算不同取值数或众数占比的入口 | 确认证据不足的只读命令：`grep -nE 'confidence_histogram\|distinct\|mode' /output/cygnus/src/scripts/summarize_reward_diagnostics.py`（只有分桶直方图）；`grep -rlE 'distinct\|mode_count' /output/cygnus/src/scripts/`（无命中） | `d035c9cd46eee7af111c52914510a95e386aa104` | `rubric-rlcr-20261209-051727-d035c9c` | **证据不足** |
| 平均置信度 | `confidence_mean`（同源 `confidence_std`、`confidence_min`、`confidence_max`） | 同上；总体值见 §4.1，按 step 见 §4.2 | C1 | `d035c9cd46eee7af111c52914510a95e386aa104` | `rubric-rlcr-20261209-051727-d035c9c` | **有值** |
| ESS 与 IS 权重分位（异步路径） | ESS `(∑w)² / ∑w²`；IS 权重分位（p50/p90/p99 等） | `runs/hydra/.hydra/config.yaml`：`trainer_mode: sync`、`rollout_is: null`、`rollout_rs: null`；同步路径不产生 IS 权重 | 只读判定命令：`grep -nE 'trainer_mode\|rollout_is\|rollout_rs' /input2/cygnus/rubric-rlcr-20261209-051727-d035c9c/runs/hydra/.hydra/config.yaml`（无权重产物） | `d035c9cd46eee7af111c52914510a95e386aa104` | `rubric-rlcr-20261209-051727-d035c9c` | **不适用** |
| 复算完整性（健康聚合复算） | 由逐样本审计复算 AUROC/Brier/ECE/accuracy，并与 `health_metrics.jsonl` 聚合行逐点比对 | `runs/health_metrics.jsonl` 有 16 行、覆盖 15 个 step（10..150；step 10 有重复 attempt）；没有 `health_rollouts.jsonl`；部署 revision 不含 `audit_health.py` | 确认证据不足的只读命令：`ls -l /input2/cygnus/rubric-rlcr-20261209-051727-d035c9c/runs/health_rollouts.jsonl`（不存在）；`wc -l /input2/cygnus/rubric-rlcr-20261209-051727-d035c9c/runs/health_metrics.jsonl`（16 行，仅聚合）；`ls /output/cygnus/src/scripts/audit_health.py`（部署 revision 不存在） | `d035c9cd46eee7af111c52914510a95e386aa104` | `rubric-rlcr-20261209-051727-d035c9c` | **证据不足** |

状态计数：10 行；有值 4 行，证据不足 5 行，不适用 1 行。

「命令」列中，有值行引用 §2 的 C1（完整命令见 §2）；证据不足行与不适用行给出的是
用于**确认证据不足**（或判定不适用）的只读命令——`grep`/`ls`/`wc`/`sed` 对已保存产物与
部署源码的读取，不产生数值，也不新增入口。因此这些行即使有命令，状态仍为证据不足。

## 4. 有值行的数值与命令输出摘要

### 4.1 总体（C1 输出）

诊断文件：`runs/reward_diagnostics/reward-diagnostics-254797.jsonl`，180,628,927 B，
321,888 行，10,059 组，step 1–157（每 step 2048 条 = 64 题 × 32 rollouts）。

| 指标 | 总体值 |
| --- | --- |
| `format_mean` | 0.961474 |
| `outcome_mean`（accuracy） | 0.636019 |
| `brier_mean` | 0.703312 |
| `reward_mean` | 1.150403 |
| `parse_status_counts` | `success: 319685`，`reasked_success: 1639`，`imputed: 564` |
| `reask_parse_failure_rate_before` | 0.006843995 |
| `reask_parse_failure_rate_after` | 0.001752162 |
| `reask_recovery_rate` | 0.743985 |
| `confidence_mean` | 0.897971 |
| `confidence_std` | 0.149028 |
| `confidence_min` / `confidence_max` | 0.0 / 1.0 |

这些是现有入口的描述统计，不是任何 Lean 定理的结论；其中 `format_mean`、
`outcome_mean`、`brier_mean`、`reward_mean` 同行列出仅为复核命令输出。

### 4.2 按 step 摘录

| step | n | 解析失败率（重问前） | 解析失败率（重问+填补后） | 重问成功率 | 平均置信度 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2048 | 0.021484 | 0.006348 | 0.704545 | 0.827026 |
| 10 | 2048 | 0.004395 | 0.000488 | 0.888889 | 0.830813 |
| 20 | 2048 | 0.0 | 0.0 | — | 0.882861 |
| 50 | 2048 | 0.001953 | 0.0 | 1.0 | 0.868945 |
| 70 | 2048 | 0.010742 | 0.000488 | 0.954545 | 0.889243 |
| 100 | 2048 | 0.011719 | 0.007324 | 0.375 | 0.915567 |
| 120 | 2048 | 0.011719 | 0.001465 | 0.875 | 0.901264 |
| 150 | 2048 | 0.008301 | 0.002441 | 0.705882 | 0.913981 |
| 157 | 2048 | 0.014648 | 0.004395 | 0.7 | 0.896075 |

step 20 没有初次解析失败，恢复率无定义，摘要记为 `—`。

### 4.3 置信度直方图（总体）

| 桶 | 计数 |
| --- | ---: |
| `[0.0, 0.2)` | 2,383 |
| `[0.2, 0.4)` | 5,298 |
| `[0.4, 0.6)` | 5,557 |
| `[0.6, 0.8)` | 11,988 |
| `[0.8, 1.0]` | 296,662 |
| 合计 | 321,888 |

`[0.8, 1.0]` 占 92.16%（运行摘要记录）。该直方图是粗粒度离散化证据，不等于
「不同取值个数」或「众数占比」。

## 5. 证据不足行的原因

| 行 | 缺失的产物/入口 | 为什么不能用现有材料补 | 需要什么才能填 |
| --- | --- | --- | --- |
| `Var(q\|y)` | 训练温度下同一 `y` 的多次打分样本 | 打分段 `temperature = 0.0`、每条 rollout 一次打分，诊断文件每 `rollout_id` 只有一行；没有重复打分产物。用均值重建或重采样会伪造条件方差 | 保存同 `y` 多次打分的逐样本产物（协议需另行裁定） |
| 贪心翻牌率代理 | 相邻 checkpoint 的逐样本配对键 `(question_hash, rollout_index)` | 诊断行没有 `question`/`question_hash`；`group_id` 每 step 新 uuid，跨 step 无可配对身份；部署 `scripts/` 无配对入口 | 逐样本保存 `question_hash` 与稳定的 `rollout_index`，并保留相邻 checkpoint 产物 |
| ties / 跨 outcome tie 对 | 逐样本 health 审计 `(c, q, question, rollout_index)` | 没有 `health_rollouts.jsonl`；部署 revision 不含 `report_health_evidence.py`；现有 `scripts/` 中 `grep -l "tie\|distinct"` 无命中 | 保存 health 逐样本记录，并用已裁定的离线入口复算 |
| 不同置信度取值个数 / 众数占比 | 计算 distinct/mode 的现有入口 | C1 只输出固定分桶直方图；新增脚本被本票禁止 | 在既有审计入口中提供该统计，或保存可按既有入口读取的逐样本记录 |
| 复算完整性 | `health_rollouts.jsonl` + 部署版 `audit_health.py` | 只有聚合 `health_metrics.jsonl`（16 行、15 step），无法从聚合反推逐样本复算；聚合-only 记录按工具设计应显式报证据不足 | 部署含 `audit_health.py` 的 revision，并为目标 step 保存逐样本审计 |

## 6. 二手记录（不进入任何结论句）

`docs/wiki/research/ticket-10-health-diagnosis-2026-12-11.md` 记录了固定运行的**训练 batch**诊断：
step 10 有 11 个不同 confidence 值，约 62% 为 0.9，跨 outcome 同分对占比 45.17%。
该报告使用的 revision 与本表相同（`d035c9cd…`），运行名相同
（`rubric-rlcr-20261209-051727-d035c9c`），但它记录的是 T10 时点的训练 batch 诊断，
不是 health 逐样本，也不是本次从已保存产物复算出的结果。

因此这些数字只作**二手记录**：它们不改变上表 ties 行、离散化子项的状态（仍为
「证据不足」），也不得被引用为当前运行的复算值或定理前提。

## 7. 本表与 spec 符号表的对应

| 表行 | spec 符号（#57） | 条件层 | 对应定理/定义 | 关系与边界 |
| --- | --- | --- | --- | --- |
| `Var(q\|y)` | `q`、`q_U`（L2 确定）、`q_R`（条件均值 `m_R`、条件方差 `v_R`）、`y` | L2（解题文本） | E3：`est_label_arm_cond_var_pos`（训练温度下 `Ĝ_R` 切片方差 `(a−b)²/8 > 0`）；`est_cond_var_zero_of_det`（greedy `Ĝ_U` 的零条件方差）；`est_total_variance`（两层分解） | 测量协议是这两条条件的经验对应物；现有产物不足以实例化，表中不写「方差为零/为正」的数据结论 |
| 贪心翻牌率代理 | `q`（greedy）、参数 `θ`、直接依赖项中的 `dq/dθ` | L2 / 解析侧 | E5：`est_direct_supported_on_flips`、`est_direct_terms_vanishing_off_flips`、`est_reward_deriv_q`；代理定义见 `proofs/README.md` 的「直接依赖项的翻牌率代理（可测定义，非 Lean 定理）」一节 | 代理是数据侧可测定义，不是 Lean 定理；包内没有定理声称网格差商等于真实翻牌率 |
| 解析失败率 | `parse_status`、格式谓词、`c`、`q` | L2（协议/机制级） | M1：`mech_reward_ge_half_of_format_valid`、`mech_reward_eq_zero_of_format_invalid`；M2：`mech_imputed_reward_ge_half`、`mech_impute_mem_unit`、`mech_rlcr_missing_label_reward_zero` | 定理给的是给定状态下的单样本奖励性质；失败率是该协议事实的频率测量，不是定理结论 |
| 重问成功率 | 重问与组内均值填补规则；`c`、`q` | L2（协议/机制级） | M2：`mech_imputed_reward_ge_half`、`mech_rlcr_missing_label_reward_zero` | 同上；该率只描述协议运行，不进入任何估计器或机制层结论 |
| ties / 跨 outcome tie 对比例 | `c`（outcome）、`q`（confidence）的联合分布 | L1/L2 联合（E2 为 agnostic） | E2：`est_reward_expectation_bridge`、`est_reward_simplify_of_valid` | E2 对任意联合分布成立、不要求独立，因此 tie 结构是允许的；但包内没有定理量化 tie 比例，该行不支撑 E2 之外的任何断言 |
| 置信度离散化（直方图、取值数/众数） | `q` 的取值支撑；E3 正性前提中的两个不同标签 `a ≠ b` | L2 | E3：`est_label_arm_cond_var_pos`；网格：`grid_cond_var_strict_order` | 直方图是 `q` 支撑的粗粒度经验描述；`est_label_arm_cond_var_pos` 只要求两个不同值，不断言不同取值个数或众数占比 |
| 平均置信度 | `E[q]`；`q_R` 的条件均值 `m_R` | L2 的跨题聚合（描述统计） | E2：`est_reward_expectation_bridge`（桥引理含 `E[(Q−C)²]`，即 Brier 项） | 平均置信度单独不决定 Brier、AUROC 或任何证据层量；表中不把它写成估计器结论 |
| ESS 与 IS 权重分位 | 重要性权重 `w`；`π_rollout`、`π_old`、`π_θ` | L3 / off-policy（E6） | E6：`est_tis_truncation_differs_witness`；ESS 在 spec 中是诊断前提，不是定理 | 同步 `trainer_mode` 不产生 `w`，故不适用；没有定理被实例化 |
| 复算完整性（健康聚合） | 无直接符号 | —（数据完整性） | 无对应 Lean 定理 | 它只是数据来源可信度前提，尤其约束 ties 行所依赖的 health 逐样本审计；不进入任何定理或结论句 |

对应关系中没有与 spec 符号表冲突的符号或定理。与 `design.md` H 节的**状态预期**相比，
服务器实测后有两点更新：解析失败率、重问成功率、平均置信度与直方图由「需服务器产物/
证据不足」变为「有值」；ties 与离散化子项由「有值（T10 二手）」收紧为「证据不足」，
二手数字不得当作复算结果。ESS 仍为不适用，`Var(q|y)`、翻牌率与复算完整性仍为证据不足。

条件层纪律：表中 ties、平均置信度等行是跨题聚合的描述统计，不得与 L2 的
`Var(q|y)=0` 或 L1 的 `p ∈ (0,1)` 组成同一命题；任何跨层组合仍是评审否决项。

## 8. 证据不足行不进入任何结论句

以下行及其缺失原因可以出现在证据边界说明中，但**不得**进入任何结论句，也不得被
改写成「为零/为正/已通过」：

- `Var(q|y)`：不得声称当前运行的条件方差为零或为正；不得用均值重建代替重复打分。
- 贪心翻牌率代理：不得给出任何翻牌率数值，也不得把网格差商当作真实翻牌率。
- ties 与跨 outcome tie 对：不得给出当前运行的 tie 比例，也不得据此评论 AUROC。
  T10 的 45.17% 等数字只按 §6 标为二手记录。
- 不同置信度取值个数 / 众数占比：不得把分桶直方图读成「只有 N 个不同取值」或
  「M% 为某值」。
- 复算完整性：不得声称健康聚合已从逐样本复算通过；只能写「聚合-only，证据不足」。

上述任一行一旦被用作结论句的证据，按 spec #57 的评审口径视为否决项。未来产物补齐后，
相应行必须重新运行现有离线入口并把状态改回「有值」，不得沿用本表的证据不足标记。

## 9. 采集边界

- 只读取已保存产物与现有离线入口；未新增脚本、未新增运行时入口、未改训练路径。
- 未启动训练、未停止或重启任务、未改 checkpoint。
- 所有数值均来自 §1 所述 revision 与运行名下的服务器产物；没有本机重采样或合成补值。

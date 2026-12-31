# T10 health checkpoint 诊断与后续实验设计

日期：2026-12-11。

## 范围与固定对象

本报告只做分析、只读查询和实验设计。没有停止、重启或修改训练，没有删除 checkpoint，没有启动新训练。

- 固定源码 revision：`d035c9cd46eee7af111c52914510a95e386aa104`
- 运行：`rubric-rlcr-20261209-051727-d035c9c`
- 远端：`/input2/cygnus/rubric-rlcr-20261209-051727-d035c9c/`
- 直接确认时间：`2026-12-11T03:07:51Z`
- 此时训练 metrics：80 行；health：8 行，最新 step 70；checkpoint 指针：80；没有 `exit_code`
- 训练配置：Qwen2.5-7B、234 步、64 题 × 32 rollouts、temperature 0.7、seed 43；`trainer_mode='sync'`
- health：test 前 500 题 × 4 rollouts、temperature 0.7、seed 43、每题独立请求 seed；打分段 greedy、最多 512 tokens，reask 最多 20 tokens

术语：step 0 是基线 health 记录；step 10 是首个训练后的 health checkpoint。AUROC 是排序指标，不是准确率。

## 结论速查

1. **step 10 AUROC < 0.6 的最强机制证据是置信度离散化与分布重叠，不是“置信度均值差太小”这一单独事实。** 训练诊断显示 step 10 只有 11 个不同 confidence 值，约 62% 的 rollout 为 0.9；跨正确/错误的同分对占 45.17%。但 health 没有保存 per-sample 数据，所以这只是机制代理证据，不是 health 的直接分布重建。
2. **health 的 correctness 包含训练 format gate。** step 10 的 format mean 只有 0.9375，因此最多 125/2000 个 rollout 因 format gate 被记为错误，即使其中可能有可判分的答案。这是与上游评测的关键协议差异，但缺少逐样本记录，不能计算它实际改变了多少标签。
3. **step 50→70 Accuracy 下降 0.007，只有 14/2000 个 rollout。** 没有 paired question/rollout 记录，不能做 paired cluster bootstrap。即使在过强的独立 rollout 假设下，差值的近似 95% 区间也为 `[-0.0364,+0.0224]`；这个区间不是有效的聚类区间，但足以表明不能断言模型持续退化。
4. **同期 AUROC、Brier、ECE 改善，不应把不同方向强行合并成“全面进步”或“全面退化”。** 它们分别受排序、绝对置信度、正确性标签和采样影响。
5. **后续仍可能增长，但不能预测必然增长。** 相对 step 0 的增幅很大；step 50–70 的 Accuracy 近持平，回答长度继续增加。应保留“继续提高、近似平台、权衡或退化”三个情景。
6. **上游指标公式大体对齐，但 health 协议与上游评测不完全对齐。** 详见 [上游源码对照](rlcr-upstream-metric-alignment.md)。
7. **step 0 和 step 10 已低于 T10 的 AUROC ≥ 0.6 判据。严格判据已经失败。** 后续改善或换协议重算不能追溯覆盖原记录。

## 反馈回路与证据限制

本地聚合复算命令（历史 aggregate-only 记录会明确报告证据不足）：

```bash
uv run python scripts/audit_health.py \
  --run-dir /tmp/cygnus-t10-health-analysis-20261211 --step 10
```

新的逐样本记录可用下列离线入口分析；它们只读取保存产物，不生成 response：

```bash
uv run python scripts/compare_health_protocols.py \
  --run-dir /persistent/run/health --step 10 \
  --train-questions /persistent/train-questions.jsonl

uv run python scripts/report_health_evidence.py \
  --before-audit /persistent/run/health/health_rollouts.jsonl \
  --after-audit /persistent/run/health/health_rollouts.jsonl \
  --before-step 0 --after-step 10 \
  --train-questions /persistent/train-questions.jsonl \
  --seed 0 --resamples 1000 --confidence-level 0.95 \
  --output-json /persistent/run/health/evidence.json \
  --output-report /persistent/run/health/evidence.txt
```

resume 后可用 `--attempt-id` / `--before-attempt-id` / `--after-attempt-id` 明确选择运行尝试。默认分析只选择具有完整聚合行和逐行审计的 attempt，不合并重复身份。若同目录存在 `health_metrics.jsonl` 但该 step 没有聚合行，默认分析拒绝该 step 并提示 `--attempt-id`；只有完全独立的审计导出（没有 metrics 文件）才按单 attempt 读取。分析工具的显式 attempt 可用于诊断已有审计行。`audit_health.py --attempt-id` 同时校验聚合和审计行，不能用它绕过完整性检查。复算报告记录被排除的部分 attempt、原因和 torn final lines。证据工具显式选择没有完整聚合行的 attempt 时，报告状态为 `incomplete_attempt_evidence`，`--strict-evidence` 返回非零。

`HealthAuditWriter` 启动时流式读取 payload refs，不将全文历史载入内存。它修复两个 JSONL 文件的损坏尾行或缺失换行，然后才允许新记录追加。一次 append 在 payload 或 record 写入失败时回滚到 append 前偏移，因此重试不会留下悬空 ref 或埋入文件中间的断行。如果回滚本身失败，writer 拒绝后续 append，让残缺字节保持为最后一行，由下次启动修复。

验收报告以完整聚合行为准；`health/audit_error` 表示逐样本证据有缺口，不会丢弃该健康点，但会作为 `health.issues` 写入 `report.json`，并显示在 `report.md` 的“健康记录问题”表。`health/error`、缺失或重复聚合仍使该点无法用于判据。

训练绑定评测在启动前读取每个评测 replica 的 `/v1/models`。`--served-model` 必须存在于响应中，且每个同 id 条目的 `root` 必须与 `CKPT_DIR/global_step_234/huggingface` 指向同一路径。评测和 vLLM replica 都能访问本地路径时按解析后的真实路径比较；否则按规范化绝对路径字符串比较。缺失 `root`、未知 served name 或不一致 root 都会拒绝评测，避免把其他 checkpoint 的结果标成当前训练运行。

原固定运行的聚合审计输出包括：

```text
PASS health_record_completeness: steps=[0,10,...,70], n=2000, groups=500
PASS auroc_threshold_red_0: AUROC=0.5497600247 < 0.6
PASS auroc_threshold_red_10: AUROC=0.5893516038 < 0.6
PASS accuracy_delta_50_to_70: 1319 -> 1305 = -0.0070
PASS per_sample_rank_evidence_absent: only aggregates; no ECDF, ties, paired correctness or cluster bootstrap
```

这个回路能确认聚合记录与判据，**不能变成 per-sample 诊断回路**：固定运行没有保存 health 的 question、rollout index、response、candidate answer、format、outcome、confidence、finish reason 或 weight step。

因此，本报告不会：

- 从正确/错误 confidence 均值反推出完整 AUROC 分布；
- 把 n=2000 当作独立问题；
- 把训练 batch 的分布冒充 health 的分布；
- 把未执行的 bootstrap、paired 分析或长度分桶写成已完成。

## 问题 1：为什么 step 10 AUROC 低于 0.6

### 已核实的数据

| Step | Accuracy | AUROC | 正确 confidence 均值 | 错误 confidence 均值 | 均值差 | format mean |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.2195 | 0.5497600 | 0.8649886 | 0.8337860 | 0.0312026 | 0.5335 |
| 10 | 0.3570 | 0.5893516 | 0.8564006 | 0.8084059 | 0.0479947 | 0.9375 |
| 20 | 0.5545 | 0.6195210 | 0.9141569 | 0.8717278 | 0.0424291 | 0.9840 |

step 10 的均值差大于 step 20，但 AUROC 更低。这个事实直接说明：**两个均值差不能解释排序质量。**

### 机制代理：训练诊断中的离散化与 ties

固定运行保存了每条训练 rollout 的 outcome、confidence、format、group、step 等诊断字段，但没有 solve response。对 step 1、10、20、50、70、80 的训练诊断重算得到：

| 训练 step | 不同 confidence 数 | 最高频值与占比 | 有重复值的 rollout 占比 | 跨 outcome tie 对占比 | AUROC | 排除跨 outcome tie 对的条件 AUROC |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19 | 0.9：1241/2048 | 99.61% | 44.02% | 0.5637 | 0.6139 |
| 10 | 11 | 0.9：1269/2048 | 99.90% | 45.17% | 0.5859 | 0.6566 |
| 20 | 8 | 0.9：1274/2048 | 100.00% | 42.95% | 0.6009 | 0.6769 |
| 50 | 16 | 0.95：925/2048 | 99.90% | 24.80% | 0.6934 | 0.7572 |
| 70 | 15 | 0.95：1237/2048 | 99.85% | 34.47% | 0.6611 | 0.7459 |
| 80 | 20 | 0.95：948/2048 | 99.85% | 23.75% | 0.6671 | 0.7191 |

“排除跨 outcome tie 对的条件 AUROC”定义为：

```text
concordant / (concordant + discordant)
```

它不是原 AUROC 的无偏替代值，也不是修改模型后的预测；它只回答“非 tie 的排序是否比包含大量半分 tie 的原指标更好”。

**判断：** 在训练分布中，ties 确实压低了原 AUROC，且正样本大量集中在 0.9/0.95。这是 step 10 health 低 AUROC 的合理机制，但仍需 health per-sample 复算确认。

### format gate 是一个独立的标签问题

health 复用 `RewardEntry`。format 无效时，代码强制 `outcome=0`、`brier=0`，不会提取 answer 并判分。confidence 仍保留，并进入 AUROC。

在训练诊断中，隔离 format gate 得到：

| 训练 step | 原始 Accuracy | format-valid 子集 Accuracy | 原始 AUROC | format-valid 子集 AUROC |
|---:|---:|---:|---:|---:|
| 1 | 0.2271 | 0.4370 | 0.5637 | 0.5941 |
| 10 | 0.3467 | 0.3960 | 0.5859 | 0.5948 |
| 20 | 0.4258 | 0.4334 | 0.6009 | 0.5955 |

这说明早期原始 Accuracy 明显受 format gate 影响；条件 AUROC 的变化较小，但它仍是训练 batch 代理。health step 10 的 6.25% format-invalid 样本需要逐条判定，不能用比例直接推算 AUROC 改变量。

### 已核查但未证实的原因

| 候选原因 | 核查结果 | 当前结论 |
|---|---|---|
| 正确答案与错误答案分布重叠/ties | 训练诊断强支持；health 缺分布 | 主要候选，未在 health 直接证实 |
| format/reward 先改善，confidence 排序滞后 | step 0→10 format、reward 大幅提高，AUROC 仅小幅提高；训练条件 AUROC 变化较小 | 有时间关联，不能宣称唯一因果 |
| reask 前后 answer/correctness/confidence 错配 | `RolloutRecord` 保持同一个 solve；confidence 只来自 scoring/reask；correctness 来自 solve answer | 代码未见错配；health 需保留字段级审计 |
| 按 response 与按 question 聚合不同 | health 是 2000 response 一次性计算，不是 500 题分别算 AUROC 再平均 | 已确认当前实现；问题级 AUROC 只能作为补充指标 |
| correctness 标签噪声/高置信错误集中于特定题型 | 无 response、gold、question 分桶 | 无法判断 |
| 长度截断导致错误 | health 只有平均 token 数，无 finish reason | 无法判断 |
| health 是严格 held-out | 500 个 question 中有 25 个与 train question 字符串重复 | 否；应报告去重子集 |
| 异步中止/权重切换干扰 health | 实际为 sync trainer；无 abort 日志 | 当前运行不支持这一解释 |
| checkpoint 自适应选择导致 overfitting | health hook 只写指标，未改训练 batch 或选 checkpoint | 当前实现没有自适应选点 |

### 后续必须增加的最小 health 记录

每个 health rollout 一行，至少保存：

```text
run_name, source_revision, health_step,
slice_index, source_index, question_hash, rollout_index,
solve_text_hash, candidate_answer, gold_answer_hash,
format_valid, outcome_train_gate, outcome_paper_eval,
confidence_initial, confidence_final, parse_status,
solve_stop_reason, solve_token_count,
scoring_stop_reason, scoring_token_count,
solve_weight_step, scoring_weight_step, reask_weight_step,
answer_reask_used, error_type
```

原始 response/scoring text 可以放在受限实验产物，不必进入 Git；聚类分析至少需要稳定的 question ID 和 rollout index。

同时新增但不覆盖原指标的字段：

- `health/auroc_response_level`：保持现有口径；
- `health/auroc_paper_eval_labels`：使用上游评测标签；
- `health/accuracy_format_valid`：只作条件统计，附 n；
- `health/format_truncated_fraction`、`health/scoring_truncated_fraction`；
- `health/confidence_unique_count`、`health/cross_outcome_tied_pair_fraction`；
- `health/question_cluster_bootstrap_*`：按 question 重采样；
- `health/dedup_*`：排除 train overlap 后的同一套指标。

## 问题 2：为什么 step 50–70 Accuracy 波动

### 已知差异

| Step | Accuracy | correct_count | AUROC | Brier | ECE | 平均回答 tokens | format | parse after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.6595 | 1319 | 0.6601317 | 0.2607311 | 0.2337292 | 732.9 | 0.9845 | 0.0020 |
| 60 | 0.6555 | 1311 | 0.6589348 | 0.2627035 | 0.2386550 | 825.1 | 0.9815 | 0.0020 |
| 70 | 0.6525 | 1305 | 0.6859814 | 0.2523673 | 0.2256350 | 877.4 | 0.9800 | 0.0010 |

step 50→70：

- Accuracy：`-0.0070`，14 个 rollout；
- format mean：`-0.0045`，对应 9 个 rollout 的均值差；它可能解释部分 outcome 变化，但没有逐题 paired 数据，不能断言 9 个就是 14 个中的同一批；
- parse after：改善；
- AUROC：`+0.02585`；
- Brier：改善 `0.00836`；
- ECE：改善 `0.00809`；
- 平均长度：增加 144.5 tokens。

训练指标的 10 步滑动平均 reward 在 step 50、60、70、80 分别为约 1.2001、1.1846、1.1837、1.1974，表现为高位波动，不支持持续单向退化。

### 统计判断

Wilson 区间（仅为 sensitivity，不替代聚类区间）：

| Step | Accuracy | 独立 rollout 假设的 95% Wilson 区间 |
|---:|---:|---:|
| 50 | 0.6595 | [0.6384,0.6799] |
| 60 | 0.6555 | [0.6344,0.6760] |
| 70 | 0.6525 | [0.6314,0.6731] |

这些区间把每题 4 rollouts 错当独立样本，只用于显示“当前差距很小”。正式结论必须使用 question cluster bootstrap。

如果保留相同 question/rollout index，后续应做 paired 统计：

```text
gained = outcome(step B)=1 and outcome(step A)=0
lost   = outcome(step B)=0 and outcome(step A)=1
delta  = gained - lost
```

再按 format、truncation、parse、答案标签翻转和长度桶分解。当前没有这些记录，所以不能判断 gained/lost 集合或错误类型迁移。

### 判断

最稳妥的说法是：**step 50–70 是近似持平的小幅波动，同时校准指标改善；是否存在真实的 Accuracy trade-off 尚未证实。**

长度增长与 format 小幅下降是后续检验对象，不是已经证明的原因。health `error_count=0` 也说明不能用运行错误解释差异。

## 问题 3：后续 Accuracy 是否还能增长

不能给出确定预测。当前只有 8 个 health 点，且最后 3 点不足以拟合平台期。

| 情景 | 需要的后续证据 | 可证伪条件 |
|---|---|---|
| 继续增长 | 后续多个 health 点的 paired Accuracy 增量超过 cluster bootstrap 区间；去重切片方向一致 | 增量持续落入噪声区间或转为负值 |
| 近似平台 | 滚动差分围绕零，format/长度变化不解释明显趋势 | 后续出现稳定且超过噪声的新增正确题 |
| 校准与正确率 trade-off | AUROC/Brier/ECE 改善，同时 paired lost questions 稳定超过 gained | 校准改善伴随 Accuracy 恢复，或 lost 不超过 gained |
| 退化 | 多个连续点 Accuracy 下降，format/parse/截断之外仍有净 lost questions | 单点下降在后续点反转 |

固定运行应保持不变，等待完整 234 步。checkpoint 选择规则必须预先声明，最终只对冻结选择的 checkpoint 做八集全量评测。health/validation 与真正 held-out test 分开报告。

## “各项指标提升 50%”：候选定义

先声明：这不是用户已确认的目标解释，也不保证可实现。按本次要求，没有把它加入 Lean4 理论证明；Lean4 范围只保留“本方法为何可能优于上游方法”的条件性命题。

建议定义为相对**冻结 baseline** 的归一化差距改善：

对于越高越好的 `M ∈ [0,1]`：

```text
Gap(M) = 1 - M
目标 = Gap(new) <= 0.5 * Gap(baseline)
等价：new >= (1 + baseline) / 2
```

对于越低越好的 `M >= 0`：

```text
目标 = new <= 0.5 * baseline
```

注意：如果 `new > 1`，代数上的 `1-new <= ...` 也会成立。因此有界指标的验收必须另外要求 `new ∈ [0,1]`，而不是把超过 1 当成功。

### 冻结 step 0 baseline 下的算术目标

| 指标 | step 0 baseline | 50% 候选目标 | step 70 | 当前是否达到算术目标 |
|---|---:|---:|---:|---|
| Accuracy | 0.2195 | >= 0.60975 | 0.6525 | 是 |
| AUROC | 0.5497600 | >= 0.7748800 | 0.6859814 | 否 |
| Brier | 0.5707282 | <= 0.2853641 | 0.2523673 | 是 |
| ECE | 0.6258150 | <= 0.3129075 | 0.2256350 | 是 |

这张表只比较同一 health 记录的算术，不证明 held-out 泛化，也不把早期 AUROC 判据改成 PASS。baseline 是否应改为“冻结预注册对照组”、是否以 step 70 或最终 checkpoint 为新 baseline，需要用户先确认。

## 分阶段、可证伪的改进方案

### 阶段 0：冻结协议并补齐证据

先完成，不训练新模型：

1. 预注册 train/validation/calibration/test 划分，按 question 去重。
2. 冻结题集、生成参数、confidence 来源、reask、判分规则、主指标、保护指标和 checkpoint 选择规则。
3. 增加 per-rollout 记录；同一 checkpoint 至少重复 health 采样 3 次，估计采样方差。
4. 保存 response 后，分别用上游评测规则和 health 训练标签规则复算。
5. 用 question cluster bootstrap 给出 paired 差值区间。

**门限：** 如果同一 checkpoint 重采样差值已经覆盖 step 50–70 的变化，就不能据此选择训练改动。

### 阶段 1：单因素校准实验

每个分支只改一个因素，使用相同训练预算：

| 分支 | 直接目标 | 不应承诺的效果 | 通过条件 |
|---|---|---|---|
| 调整 Brier 项权重 | Brier/ECE、reward trade-off | Accuracy 必然提高 | 校准改善且 Accuracy/格式/长度保护指标不过保护门限 |
| proper scoring rule 对照 | 置信度绝对值与校准 | AUROC 必然提高 | 冻结协议上校准指标稳定改善 |
| confidence ranking 辅助目标 | AUROC、减少 ties | Brier/ECE 必然改善 | AUROC 提升且高置信错误、ECE 不恶化 |
| 多次 rubric 打分并聚合 | 打分方差、Brier | 独立同分布的 1/K 方差下降 | 实测收益超过增加推理成本；记录相关性 |
| post-hoc calibration | Brier/ECE | Accuracy/AUROC 必然提高 | 仅用 calibration split 拟合；在独立 test 上改善 |

单调的 post-hoc calibration 通常不会改变无 ties 的 AUROC，但离散 confidence 的 tie 处理必须实测；不能把它宣传为排序方法。

### 阶段 2：训练采样实验

分别检验：

- mixed-group/difficulty-aware sampling；
- zero-variance group 的比例；
- 每题 rollouts 数与有效梯度比例；
- train overlap 去除。

使用固定计算预算对照，区分“训练效率提高”和“独立 test 泛化提高”。不能只因为 mixed groups 增多就宣称方法更好。

### 阶段 3：长度与截断实验

先按 solve length 和 finish reason 分桶，再选择：

- token budget；
- 长度控制；
- 生成策略。

不能同时改多个因素。记录 truncated solve 是否被排除训练、是否进入 health、是否被打分段看到。

### 阶段 4：稳定性与 checkpoint 选择

在独立 validation 上检验：

- EMA/weight averaging；
- 明确的 Pareto checkpoint 选择；
- 多次采样的均值与区间。

禁止根据 test 挑点。step 50 的 Accuracy 较高而 step 70 的校准指标较好，两者存在 trade-off；缺指标的点保留，不删除 checkpoint。

### 阶段 5：组合与复核

只组合通过单因素门限的改动，用相同预算、多个 seeds 复验。最终：

1. 冻结 checkpoint；
2. 八集全量评测；
3. RLCR-math、标准 GRPO 与 rubric-rlcr 使用同一框架、同一数据、同一步数、同一协议；
4. 同时报告原始指标、归一化改善、区间和保护指标；
5. 未达到 50% 时如实报告，不只展示改善项。

## 当前建议的优先级

1. **先完成上游/health 同输入复算与 per-sample 记录设计。** 这是可比性的前提。
2. **不要根据 step 50–70 的 0.007 差值立即改训练。** 先估计聚类和采样不确定性。
3. **把 AUROC 的离散化/ties 作为独立诊断目标。** 不要仅追求正确/错误均值差变大。
4. **保持固定 T10 不变，等待更多 health 点。** 早期 AUROC 判据仍记为失败。
5. **先确认“提升 50%”的 baseline 和指标定义，再承诺验收目标。**

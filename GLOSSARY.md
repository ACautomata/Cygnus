# Cygnus

Cygnus 研究一种训练推理模型的方法：模型先答题，再用 rubric 给自己的解答打分，打分给出的置信度参与训练奖励。本词表统一讨论这个方法时的用词。

## Language

### 方法

**rubric-rlcr**:
本项目的方法。policy 先给出解题段，再用 rubric 打分给出置信度。奖励的组成和 RLCR 相同，区别是置信度来自打分段。
_Avoid_: 我们的方法, RS-RLCR

**标准 GRPO (Standard GRPO)**:
只用格式和答案正确性做奖励的基线方法。它是 RLCR 论文里的 RLVR。
_Avoid_: RLVR, RLVR 基线

**RLCR**:
论文 arXiv:2507.16806 提出的方法。policy 在回答中同时输出不确定性分析和置信度。奖励由格式、答案正确性和 Brier 项组成。
_Avoid_: confidence reward, 校准奖励法

**续训 (Continued RL)**:
在已经完成一轮 RL 训练的模型上，用同一个 RL 框架继续训练。
_Avoid_: RL 后训练（它也指整个 RL 后训练阶段）, continual RL

**格式习得 (Format Acquisition)**:
模型通过训练学会输出协议要求的新标签。RLCR 要求模型学会 `<analysis>` 与 `<confidence>`；rubric-rlcr 的解题段格式与模型原有格式一致，不需要它。
_Avoid_: format learning, 格式对齐

**输出协议 (Output Protocol)**:
模型对调用方承诺的输出结构：标签的种类、顺序与含义。训练奖励里的格式项定义并维持这个结构。
_Avoid_: output format, 输出格式（与奖励里的格式项混用）

**协议兼容 (Protocol Compatibility)**:
训练后的模型在原有输出协议下仍能正常作答，且常规响应不新增字段。
_Avoid_: 格式兼容（会与奖励里的格式项混淆）, backward compatibility

**按需置信度 (On-demand Confidence)**:
置信度只在调用方显式请求时，由单独一轮 rubric 打分产生；常规解题响应不含它。
_Avoid_: 每轮置信度, always-on confidence

**对比组 (Baseline Arm)**:
和 rubric-rlcr 用同样数据、同样步数训练出来的另一个方法的结果。本项目有两个：标准 GRPO 和 RLCR。
_Avoid_: baseline（不加说明时）

### 一条 rollout 的组成

**解题段 (Solve Segment)**:
一条 rollout 中 policy 回答题目的部分。它包含思考和最终答案，不表达置信度。
_Avoid_: 答案段, 第一轮, solve turn

**打分段 (Scoring Segment)**:
policy 在解题段之后生成的部分。它依据 rubric 评估解题段，并给出置信度。它是对已有解答的评估，不是对题目的回答。
_Avoid_: 第二次 forward, 第二轮, turn, 评判段

**打分器 (Scorer)**:
生成打分段的一方。在本项目里，打分器就是被训练的 policy 自己。
_Avoid_: judge, 评判模型

**rubric 打分 (Rubric Scoring)**:
policy 依据 rubric 逐条检查一段解题段并给出置信度的活动。
_Avoid_: forward, 自评, 评判

**rubric**:
一组固定的通用检查项。所有题目共用同一份 rubric。
_Avoid_: checklist, 检查表, 评分标准, 每题 rubric

**检查项 (Check)**:
rubric 中的一条。每一条要求打分段检查解答的一个方面。
_Avoid_: criterion, 判据

**置信度 (Confidence)**:
打分段给出的一个 0 到 1 之间的数。它表示 policy 认为解题段答案正确的概率。
_Avoid_: confidence score, 确定性

**解析失败 (Parse Failure)**:
打分段没有给出一个可以读取的置信度。
_Avoid_: 格式错误（这是解题段的概念）

**截断的 rollout (Truncated Rollout)**:
解题段写到长度上限还没有结束的 rollout。它不参与训练。
_Avoid_: 超长样本, overlong

**组 (Group)**:
同一道题目的一批 rollout。
_Avoid_: batch

### 奖励

**奖励 (Reward)**:
训练时给每条 rollout 的一个数。它由格式、目标值和 Brier 项组成。
_Avoid_: score, 分数

**格式 (Format)**:
解题段的输出是否符合约定的标签顺序。符合为 1，不符合为 0。
_Avoid_: format reward, 格式奖励

**目标值 (Outcome)**:
解题段的答案是否正确。正确为 1，错误为 0。
_Avoid_: 标签, label, ground truth, accuracy

### 续训与保留

**灾难性遗忘 (Catastrophic Forgetting)**:
续训后模型丧失原有能力，表现为在原有任务上大幅、稳定的回退，而不是单次波动。它是能力层面的判断。
_Avoid_: 掉点, 指标回退

**指标回退 (Benchmark Regression)**:
续训后模型在预先声明的原有 benchmark 上，分数相对 step 0 下降。是否构成回退由预先声明的容差与统计判据决定。
_Avoid_: 掉点, 遗忘

### Health 证据

**health check**:
训练过程中在固定健康切片上运行解题段和打分段，并保存原 health 聚合的检查。它不是严格 held-out test。

**逐样本审计 (Health Audit)**:
与每次 health rollout 关联的身份、原文引用、目标值、置信度、解析、截断和错误记录。审计是附加证据，不改变训练奖励或生成路径。

**复算 (Reconciliation)**:
从保存的逐样本审计重放原奖励和 Calibrator，并验证原 health 聚合来自同一批 rollout 的过程。

**证据不足 (Insufficient Evidence)**:
只有历史聚合、缺行或配对不完整到无法定义所请求统计时的显式状态。不能用均值重建分布，也不能回退到独立 rollout 区间冒充聚类区间。

**train-overlap 去重视图 (Deduplicated View)**:
按 question 内容哈希排除与训练题重合的 health rollout 后得到的补充视图。它保留全量结果，不表示执行了 held-out test。

**question-cluster paired bootstrap**:
以 question 为整簇有放回重采样，跨 checkpoint 按 question 与 rollout index 配对的区间估计。缺失配对单独计数，不记为错误。

**ties**:
不同目标值的 rollout 具有相同置信度时形成的排序同分对；每对对 AUROC 贡献半分。

**gained / lost / missing**:
同一 question/rollout 在两个 checkpoint 的目标值由错变对、由对变错，或一侧不存在。missing 不纳入 correctness 差值，单独报告。

**Brier score**:
评测用的指标。它是置信度与目标值之差的平方，在全部样本上取平均。越小越好。

**Brier 项 (Brier Term)**:
奖励里对应 Brier score 的那一项。一条 rollout 的 Brier 项是 1 减去它的 Brier score。越大越好。
_Avoid_: 校准奖励, calibration reward

**填补 (Imputation)**:
解析失败时给置信度补一个值的作法。补的值是该组内其它置信度的均值。
_Avoid_: 默认值, fallback

### 评测

**校准能力 (Calibration Ability)**:
policy 借助 rubric 打分，把解题时已经形成的判断显式化为置信度，并使置信度与正确性保持一致的能力。rubric 打分激活这一判断，而不是从零产生它；Brier 项通过改变解题段间接训练它。
_Avoid_: calibration 能力, 置信度能力, 自我校准

**校准指标 (Calibration Metric)**:
衡量置信度与实际正确率是否一致的指标。本项目用 AUROC、Brier score 和 ECE。
_Avoid_: 置信度指标

### 概率模型

**信息状态 (Information State)**:
置信机制给出置信度时能够获得的信息，形式化为条件 σ-代数 `𝓕`。它包含解题段和确定性计算，不包含潜在正确性。
_Avoid_: 条件 y, 上下文

**潜在正确性 (Latent Correctness)**:
相对于信息状态未定的正确性指示变量 `C`。逐题正确率是 `p = P(C=1 | 𝓕)`。
_Avoid_: 标签, ground truth

**条件 Brier 风险 (Conditional Brier Risk)**:
`E[(Q-C)^2 | 𝓕]`，即给定信息状态时置信度 `Q` 的期望平方误差。
_Avoid_: Brier score（样本聚合指标）

**确定性打分 (Deterministic Scoring)**:
给定信息状态后置信度不再随机的打分方式；`Q` 是 `𝓕`-可测的。
_Avoid_: greedy（解码配置）

**严格优势域 (Strict Superiority Domain)**:
一个非空的参数或 rollout 条件集合，在该集合上我们的方法相对 RLCR 的某个声明泛函满足严格不等式，并有显式见证。
_Avoid_: 无条件全面更优

# Cygnus

Cygnus 研究一种训练推理模型的方法：模型先答题，再用 rubric 给自己的解答打分，打分给出的置信度参与训练奖励。本词表统一讨论这个方法时的用词。

## Language

### 实验入口

**训练启动器**：
`cygnus train` 下负责校验环境、记录运行配置和启动训练的命令。例如，`uv run poe train-rubric-rlcr` 调用 `python -m cygnus.cli train rubric-rlcr`。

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
和 rubric-rlcr 用同样数据、同样步数训练出来的另一个方法的结果。标准 GRPO 和 RLCR 是论文基线；旧 rubric-rlcr 同时是 rubric-rlcr-st 的同预算对照。
_Avoid_: baseline（不加说明时）

**rubric-rlcr-st**:
打分段也接收策略梯度的 rubric-rlcr 并列臂。解题段与打分段分别按题目成组，各自计算 GRPO advantage，共用同一套 policy 权重。它不包含价值网络。
_Avoid_: actor-critic, critic 模型, critique 模型（作为独立模型时）

**rubric 条件化的内生自评 (Rubric-conditioned Endogenous Self-assessment)**:
同一个 policy 依据原始问题、自己的完整解题段与固定 rubric，评估最终答案正确概率的能力；`rubric-rlcr-st` 直接训练这种能力。「内生」指解题与自评由同一套权重生成和更新，不是额外分类头、隐状态探针或外置模型蒸馏。
_Avoid_: 内生自评分类器, 内部分类器, 内化分类器, rubric as the classifier

**rubric 条件化 (Rubric Conditioning)**:
以固定 rubric 规定 policy 自评时的检查方向，并由 policy 完成证据到正确概率的映射；rubric 本身不是被训练的模型。
_Avoid_: rubric as the classifier, rubric 分类器

**外置正确性分类器 (External Correctness Classifier)**:
RLCR §4.1 的 BCE/Brier 对照模型：独立于答案生成 policy，以问题和生成解答为输入，用解答正确性标签监督并输出正确概率。它不改变答案生成器，也不是 Cygnus 内生自评的别名。
_Avoid_: 内部分类器, policy 自评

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

**自省 rubric (Reflective Rubric)**:
rubric-rlcr-st 使用的版本化通用检查项。它要求打分段把具体证据、独立验算和答案切题检查连接到最终答案的正确概率。
_Avoid_: critique prompt（它还包括消息结构与输出协议）, 每题 rubric

**rubric**:
一组固定的通用检查项。所有题目共用同一份 rubric。
_Avoid_: checklist, 检查表, 评分标准, 每题 rubric

**置信对象 (Confidence Target)**:
置信度所判断的命题。在本项目中，它是「解题段最终答案正确」，不是「打分段分析可靠」或「打分段输出格式正确」。
_Avoid_: critique 自身置信度, 对分析的信心

**检查项 (Check)**:
rubric 中的一条。每一条要求打分段检查解答的一个方面。
_Avoid_: criterion, 判据

**置信度 (Confidence)**:
打分段给出的一个 0 到 1 之间的数。它表示 policy 认为解题段最终答案正确的概率，置信对象不是打分段自身的分析或输出。
_Avoid_: confidence score, 确定性, breeder score（Brier score 的误写）

**解析失败 (Parse Failure)**:
打分段没有给出一个可以读取的置信度。
_Avoid_: 格式错误（这是解题段的概念）

**截断的 rollout (Truncated Rollout)**:
解题段或打分段写到各自长度上限还没有结束的 rollout。对应段不参与训练，并保留截断审计。
_Avoid_: 超长样本, overlong

**打分段训练门 (Scoring Training Gate)**:
rubric-rlcr-st 决定一条打分段能否接收梯度的输出协议判定。通过段的奖励是 Brier 项；未通过段的奖励为 0、损失掩码为 0，并保留在组统计和诊断中。
_Avoid_: 打分段格式奖励, 打分段填补

**组 (Group)**:
同一道题目的一批 rollout。
_Avoid_: batch

**打分组 (Scoring Group)**:
同一道题目的一批打分段。rubric-rlcr-st 在每组内用打分段各自的 Brier 项计算 GRPO advantage，与解题段的组分开。
_Avoid_: critique batch

**打分段重问 (Scoring Re-ask)**:
打分段初次没有给出可读取的置信度时，请求 policy 补答一次的活动。它产生的文本与打分段分开记录。
_Avoid_: 用户追问, follow-up

### 奖励

**奖励 (Reward)**:
训练时给每条 rollout 的一个数。它由格式、目标值和置信度按奖励形状组合而成。
_Avoid_: score, 分数

**奖励形状 (Reward Shape)**:
奖励把格式、目标值与置信度组合成一个数的规则。本项目有两个：按论文代码的形状，和双峰奖励。形状由配置选择，默认按论文代码。
_Avoid_: reward form, 奖励形式, 奖励函数

**双峰奖励 (Bimodal Reward)**:
一种奖励形状：在「做对且置信度高」与「做错且置信度低」两处取高值，在「做对但置信度低」与「做错但置信度高」两处取低值，四角之间由置信门平滑连接。
_Avoid_: 双峰函数, bimodal reward

**正确峰 (Correctness Peak)**:
双峰奖励中「做对且置信度高」所在的角，是奖励的全局最大值。
_Avoid_: 高置信正确角

**自知峰 (Self-Awareness Peak)**:
双峰奖励中「做错且置信度低」所在的角。它奖励的是对自身错误的自知，取值低于正确峰。
_Avoid_: 诚实峰

**低估谷 (Underconfidence Valley)**:
双峰奖励中「做对但置信度低」所在的角，取中间的谷值。
_Avoid_: 保守谷

**高估谷 (Overconfidence Valley)**:
双峰奖励中「做错且置信度高」所在的角，是奖励的全局最小值。它低于低估谷，所以同一个错误在报高置信度时受罚更重。
_Avoid_: 自信错误角

**置信门 (Confidence Gate)**:
把置信度映射到 0 到 1、在两端精确取到 0 与 1、并在中间严格递增的平滑函数。双峰奖励用它连接四角。
_Avoid_: 门函数, logistic 门

**判定中心 (Decision Center)**:
置信门的中点，表示「我认为我比一半更可能对」的那条置信度线。它固定为 0.5，不是可调参数。
_Avoid_: 阈值, 分界线

**过渡带宽度 (Transition Width)**:
置信门的斜率参数。它决定置信度多快完成判定中心附近的过渡；它不改变最优置信度，只改变梯度带的位置与宽度。
_Avoid_: 温度, 平滑度

**做对溢价 (Correctness Premium)**:
同一置信度下做对的奖励减去做错的奖励。它随置信度变化；在双峰奖励下，低置信度时它为负，即「做错但自知」优于「做对但低估」。
_Avoid_: 正确性优势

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
policy 借助 rubric 打分，把解题时已经形成的判断显式化为置信度，并使置信度与正确性保持一致的能力。旧 `rubric-rlcr` 通过解题段间接训练它，`rubric-rlcr-st` 直接训练打分段；它描述的是概率型置信度，判定型置信度的臂不追求它。
_Avoid_: calibration 能力, 置信度能力, 自我校准

**自评证据利用 (Self-assessment Evidence Use)**:
policy 把解题段中已有的推理、计算和切题性证据转化为最终答案正确概率的过程。「自评证据利用失败」是过度自信的候选机制；自我确认偏置只是其中一种解释，不是已由本项目识别的因果。
_Avoid_: 无法自行 review, 解答中没有校准信息, 已证明的自我确认偏置

**数值校准 (Numerical Calibration)**:
报告的置信度与相同置信水平下的实际正确率相符；ECE 衡量分箱后的偏差幅度，Brier score 是同时受校准与判别影响的概率预测误差，不是纯校准误差指标。它不等同于按样本区分对错的能力。
_Avoid_: 判别能力, 校准的全部含义

**正确性判别 (Correctness Discrimination)**:
置信度把正确解答排在错误解答之前的能力，由 AUROC 衡量。常数置信度即使数值校准，也没有正确性判别能力。
_Avoid_: 校准, 分类准确率, 过度自信缓解

**训练同款打分评测 (Training-Prompt Scoring Evaluation)**:
使用训练阶段相同的打分提示，对已保存的解题段生成打分段并评测其置信度。
_Avoid_: critique 测试一, 训练测试

**用户追问置信度评测 (User Follow-up Confidence Evaluation)**:
在解题段之后追加一轮自然语言用户追问，要求 policy 直接报告解题段最终答案正确的概率，再评测该置信度。它与机器触发的打分段重问不同。
_Avoid_: critique 测试二, confidence reask

**置信度请求路径 (Confidence Request Path)**:
获得同一解题段置信度的提示与对话方式。本项目区分训练同款打分与用户追问两条路径；两条路径的提示分别固定。
_Avoid_: critique prompt（不能区分两条路径）

**校准指标 (Calibration Metric)**:
置信度质量的报告指标集合：ECE 报告分箱数值校准误差，Brier score 报告概率预测误差，AUROC 报告正确性判别，三者不可互相替代。在判定型置信度的臂上它们是报告量，不是优化目标。
_Avoid_: 置信度指标, AUROC 是数值校准指标

**概率型置信度 (Probabilistic Confidence)**:
最优报告是实际正确率本身的置信度。按论文代码的奖励形状属于这一类：期望奖励在置信度等于实际正确率时最大。
_Avoid_: 分级置信度

**判定型置信度 (Decisive Confidence)**:
最优报告是「比判定阈值更可能对」这一判定的置信度，取值集中在两端而不是分散在中间。双峰奖励属于这一类：它把置信度训练成对自身正确性的判定，而不是概率估计。
_Avoid_: 二值置信度, 自验证置信度

**置信度双峰 (Confidence Bimodality)**:
置信度在样本上分成两簇，一簇接近 0、一簇接近 1，且两簇各自与目标值对齐。它才是衡量置信度是否仍有区分度的对象。
_Avoid_: 误差双峰（误差平方分成两簇不需要任何区分度：模型全报 1.0 时也成立，不能作为判据）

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

### 冻结 rollout 估计器对照（研究审计）

**冻结 rollout (Frozen Rollout)**:
研究审计中固定策略点、固定样本的一组 rollout。估计器对照只在这批样本上比较，不做端到端训练，也不改变 rollout 分布。
_Avoid_: 重采样训练, 在线 rollout

**self-inclusive 组均值 (Self-inclusive Group Mean)**:
把被分析的那条 rollout 也算进去的组内奖励均值基线。它把一阶梯度项缩放为 `(K-1)/K`，因此有偏。
_Avoid_: 组均值（不加说明时）

**leave-one-out (LOO)**:
把被分析的那条 rollout 排除在外的组内均值基线。在组内独立、score 零均值条件下无偏。
_Avoid_: 留一法交叉验证

**尺度补偿 (Scale Compensation)**:
把 self-inclusive 组均值直接乘以 `K/(K-1)` 的基线。它不是 self-inclusive 估计器的偏差修正，可能摧毁梯度信号。
_Avoid_: 无偏化

**加权 baseline (Weighted Baseline)**:
`b = Σ_j w_j R_j / Σ_j w_j` 形式的基线。无偏条件是 `E[b·D̄] = 0`，必须显式核验，不能从 LOO 定理继承。
_Avoid_: 重要性采样

**Rao–Blackwell 化 (Rao-Blackwellisation)**:
置信度可枚举时，用条件期望替代采样置信度的估计器。它不增大梯度方差，消除的部分称为条件方差占比。
_Avoid_: 置信度平均（不加口径时）

**零信号 (Zero Signal)**:
冻结组期望梯度为零的状态。零方差或低方差在此时不构成改进证据。
_Avoid_: 收敛, 稳定

### 研究审计术语与证据边界

**统一研究审计命令 (Unified Research Audit Command)**:
`cygnus audit information`，按输入声明分派 T1 信息状态声明、T2 联合策略桥梁、T3 奖励形状对照、T4 估计器对照、T5 有限策略优化与 T6 真实材料审计。退出码 `0` 表示未反驳或证据门报告，`1` 表示声明被反驳（含 T2/T3），`2` 表示非法或不相容声明。

**独立精确复算 (Independent Exact Recalculation)**:
`proofs/verifiers/recompute_*.py` 不导入 `cygnus`，从输入声明独立计算精确有理数结果，核对审计报告。复算一致不等于 Lean 已证明该实例。

**确定性精确枚举 (Deterministic Exact Enumeration)**:
T3 候选奖励对照在冻结有限原子上逐项精确计算，不使用随机抽样、重采样或共同随机数。

**候选推导 (Candidate Derivation)**:
T3 的评估候选不是预先固定的形状列表，而是由同一冻结有限定律上已确认的 T2 缺陷（联合正确率倒置、边际到条件桥梁失效）加上声明中的扩展（额外 Brier 权重、双峰宽度、附加候选）和排除项推导得出；每个候选记录来源、针对缺陷、决定与理由。

**精确有理数路径 (Exact Rational Path)**:
审计输入中的所有有理数、权重、置信度与概率一律以字符串或整数解析为 `Fraction`，显式拒绝 Python `float` 与布尔值；人类可读长分数只做整数截断显示，不经过浮点。超越候选（如 logistic 门）用有理区间与余项界包络，不冒充精确有理值。

**显式轨迹输入 (Explicit Trajectory Input)**:
T6 允许在声明中列出显式轨迹输入文件，逐条记录 `question/group/solve_segment/confidence/outcome/reward_components/token/logprob/mask`。仓库内 witness 夹具只验证完整与降级路径，`trajectory_input_kind` 标明类别，不能冒充论文官方 rollout；没有输入时仍输出 `insufficient_evidence`。

**字段能力降级 (Field Capability Downgrade)**:
轨迹材料缺少某字段时，依赖该字段的测量单独降级为 `insufficient_evidence` 并列出缺失字段；其余可测量项仍按现有字段精确计算，不生成替代数值。

**倒置频率 (Counterexample Frequency)**:
T6 在含至少两个不同解题段的 `group` 内，比较平均总奖励最高的段与平均正确率最高的段；若前者平均正确率严格更低，该组记为严格正确率倒置。频率 = 倒置组数 / 可判定组数。

**冻结 actor score 代理梯度 (Frozen Actor Score Surrogate Gradient)**:
T6 在 token/logprob/mask 齐全时，用组内奖励均值基线计算优势，并按 mask 对行为 log-prob 加权求和得到的精确 score 加权统计；它不含模型参数 Jacobian，也不是训练更新或真实策略梯度实测。

**捆绑改动 (Bundled Estimator Change)**:
T5 中同时改变基线与置信度处理（如 LOO 与 Rao–Blackwell 精确置信度期望）的候选臂。报告显式标注其改动组件，并保留同奖励下的单组件对照臂与统一排名规则，避免把捆绑收益归因于单一组件。

**单组件对照臂 (Single-component Estimator Arm)**:
T5 中相对论文原始估计器只改动一个组件（基线或置信度处理）的臂；它们与捆绑臂在同一排名池中比较，但单列展示。

### 证明覆盖

**证明绑定 (Proof binding)**：
具有稳定 ID 的实现与 Lean 定理之间的一条关系。适用条件、参数映射和一致性测试按关系记录，同一实现或定理可参与多条关系。

**覆盖缺口 (Coverage gap)**：
独立覆盖策略要求对应、但尚无绑定的目标。无直接运行时对应物且已说明理由的独立定理仍参加 Lean 构建。

**一致性测试 (Consistency test)**：
在指定输入上比较实现行为和数学定义的可执行检查。通过结果只覆盖实际检查的输入。

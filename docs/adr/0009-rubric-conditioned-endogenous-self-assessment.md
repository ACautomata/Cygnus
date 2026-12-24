---
status: accepted
---

# 用 rubric 条件化的内生自评表述方法，不把 policy 称为分类器

本项目的核心观点是：RLCR 用独立模型展示了「问题与解答 → 解答正确概率」这一外置正确性分类目标；`rubric-rlcr-st` 则用固定 rubric 引导同一个 policy 检查自己的完整解题段，并用打分段 Brier 奖励直接训练这一概率评估。正式名称采用 **rubric 条件化的内生自评**，简称 **内生自评**。贡献不是首次提出 Brier classifier，而是把外置正确性分类所监督的概率评估目标转化为共享 policy 的内生自评训练，同时保持按需置信度与原有解题协议。

本 ADR 只固定论文概念、解释和声明边界，不改变 ADR-0008 的训练设计，也不声称 `#142` 的实验已经验证该解释。

## 与 RLCR 外置正确性分类器的对应

RLCR arXiv:2507.16806v2 §4.1 Eq. 9–10 分别从 Qwen2.5-7B Base 初始化独立模型，以问题 `x`、RLVR 生成的解答 `y` 和正确性标签 `c = 1{y ≡ y*}` 构造 BCE/Brier classifier。其中 Brier classifier 最小化 `E[(fθ(x,y) − c)²]`；输出是连续正确概率，不要求阈值化成二值判定。它的答案生成器仍是 RLVR，因此对照表中的准确率与 RLVR 相同。

| 组成 | RLCR 外置 Brier classifier | rubric 条件化的内生自评 |
| --- | --- | --- |
| 评估输入 | 原始问题与 RLVR 完整解答 | 原始问题、自己的完整解题段与固定自省 rubric |
| 监督目标 | 解答正确性 `c ∈ {0,1}` | 同一个保存解题段的目标值 `c` |
| 概率输出 | `fθ(x,y)` | 打分段给出的置信度 `q` |
| 统计目标 | Brier 风险 `E[(fθ(x,y) − c)²]` | 打分段奖励 `1 − (c − q)²` |
| 参数与生成器 | 独立模型，不参与答案生成 | 与解题器共享 policy 权重 |
| 优化机制 | 在冻结的 RLVR 输出上做监督训练 | 打分段独立成组，以 Brier 项计算 GRPO advantage |
| 生成开销 | 需要另一个大模型的训练与推理 | 按需生成打分段，不维护第二套模型 |

两者共享的是**条件正确概率估计与 Brier 风险**，不是同一种学习算法。监督 MSE 对标量输出做梯度下降，与对整段生成轨迹施加 GRPO 策略梯度不等价；后者还受组内标准化、采样、输出协议门和两段共享权重更新影响。因此只能称「统计目标对应」，不能称「RLCR Brier classifier 的同一训练过程」。

## 内生与 rubric 条件化

「内生」指答案和正确性自评由同一个 policy 生成，且 `rubric-rlcr-st` 让打分段参与这套权重的更新。它不指读取 hidden states 的 probe、不指额外分类头，也不指先把外置 classifier 蒸馏进 policy。

「rubric 条件化」指 rubric 把不确定推理、计算保真、独立验算与答案切题检查设为自评的计算脚手架。真正完成「证据 → 正确概率」映射的是 policy，rubric 是固定条件文本和归纳偏置。因此不采用 **rubric as the classifier**：它适合作为直观类比，但会误置学习主体。

也不采用「内生自评分类器」「内部分类器」或「内化分类器」命名本方法。前两者容易暗示内部附加分类模块，后者容易暗示外置模型蒸馏。`classifier` 仅在引用 RLCR 外置基线、附录诊断实验或解释统计对应时使用。

## overconfidence 的解释链

代码场景提供了具体动机：policy 阅读自己此前生成的代码时，已有结论与论证可能锚定后续评价，使 review 延续对原答案的支持，而不是有效寻找反例。论文叙事将这种候选机制表述为 **自评证据利用失败**：不是解答中没有正确性证据，而是 policy 没有可靠地把已有证据转化为正确概率。自我确认偏置是该失败的一种解释，不宣称它是唯一来源。

RLCR 原文提供三类相容的观察，但没有单独证明上述因果：

1. 附录 H.1 显示 RLVR 的置信度大量集中在 `0.9–1.0`；OOD 中报告 `0.8–0.9` 的预测平均准确率约只有 `0.3`。这是过度自信现象，不是原因证明。
2. §4.1 的外置 BCE/Brier classifier 读取同样由 RLVR 生成的 `(x,y)`，就能改善校准。这支持「答案文本含有可进一步利用的正确性信息」，但外置模型的容量、独立性与监督方式也同时改变，不能据此隔离自我确认偏置。
3. 附录 G 的小规模 analysis classifier 读取带 uncertainty analysis 的 RLCR 输出，优于读取普通 RLVR 输出的 baseline；到 7B 时两者接近。论文据此强调 classifier capacity 与 CoT 内容的关系。这支持显式分析在有限容量下提供校准信息，但不是 self-review 偏置的因果实验。

由此形成待检验的机制叙事：**自我确认偏置可能妨碍自评证据利用；rubric 提供反证与独立验算的脚手架；打分段 Brier outcome feedback 直接训练证据到正确概率的映射。**前一句是候选解释，后两句是方法设计；三者不能合并写成已验证因果。

## 校准、判别与使用价值的声明边界

过度自信是报告的置信度高于实际正确率，不能由「答错」或「review 未发现错误」单独推出。数值校准与正确性判别必须分别报告：

- ECE 衡量分箱数值校准误差；Brier score 衡量概率预测误差，同时受校准与判别影响，不是纯校准误差；AUROC 衡量置信度对正确与错误解答的排序。
- 模型始终报告 `q = 0.6`、实际正确率也是 `0.6` 时，可以数值校准却没有判别能力，AUROC 为 `0.5`。
- ECE 不区分高估与低估，AUROC 改善不单独证明过度自信缓解；Brier/ECE 改善也不单独证明模型更会定位错误解答。
- 若要主张置信度能减少高置信错误代码被接受，还需报告 risk–coverage，或不同置信阈值下自动接受样本的错误率；概率指标本身不等于使用价值。

`#142` 的主判据仍是 held-out AUROC 提升且 Brier score 不恶化，同时报告 ECE、常规解题准确率与输出协议保留。这是联合验收标准，不是对 self-confirmation 机制的识别。

要把自我确认偏置从解释升级为因果结论，至少需要保持直接 Brier 打分段训练不变，对照「有自省 rubric／无 rubric、只报告置信度」，并检查错误解答上的过度置信是否定向下降。固定 checkpoint 的提示对照只能评估提示路径，不能替代训练消融。

## Considered Options

- **rubric 条件化的内生自评分类器。** 能直接连接 RLCR 的 classifier 基线，但容易让读者寻找分类头、probe 或独立分类模块。拒因：术语歧义掩盖共享 policy 的真正贡献。
- **rubric as the classifier。** 简短，适合口头类比。拒因：rubric 不是学习主体，policy 才完成正确概率映射。
- **内部／内化自评。** 表达简洁。拒因：「内部」容易指 hidden states，「内化」容易指外置模型蒸馏。
- **完全避开 RLCR classifier 对照。** 可以避免术语混淆。拒因：会丢失 Eq. 10 与打分段 Brier 奖励之间最有解释力的统计联系，也容易把已有目标误写成新发明。

## Consequences

- 论文方法名统一用「rubric 条件化的内生自评」；「外置正确性分类器」只用于 RLCR 的独立 BCE/Brier 模型。不得把 `rubric-rlcr-st` 写成新增分类头或 critic 网络。
- 核心贡献写成「外置正确性概率评估目标 → 共享 policy 的内生自评训练」，不写成「首次提出 Brier classifier」。
- 与 RLCR 的比较必须同时交代共享 Brier 风险和不同优化机制，不能由静态 Bayes act 相同推出有限训练效果相同。
- overconfidence 叙事可以解释方法动机，但实验报告必须把现象、机制假设与已识别因果分开；未运行的新消融不产生结果声明。
- 本 ADR 与 ADR-0003 的共享 policy、ADR-0005 的按需置信度、ADR-0008 的打分段独立 GRPO 训练一致。它不提供新的奖励形状，也不改变 ADR-0007 的判定型置信度边界。

## 来源

- RLCR, *Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty*, arXiv:2507.16806v2：§4.1 Eq. 9–10、表 1、附录 G、附录 H.1。原文入口：<https://arxiv.org/html/2507.16806v2>。
- 本仓库的原文核查索引：`docs/wiki/rlcr/05-method-and-protocol.md`、`docs/wiki/rlcr/09-ablations-and-baselines.md`、`docs/wiki/rlcr/10-generalization-and-distributions.md`。
- 训练机制：`#142` 与 `docs/adr/0008-train-scoring-segments-as-separate-grpo-groups.md`；本次术语决策：`#185`。

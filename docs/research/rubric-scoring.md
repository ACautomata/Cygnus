# rubric 打分：一手来源调研

一句话结论：rubric 打分的标准做法是「离线为每题生成一份带权重的判据 → judge 逐条独立判定 → 加权平均成一个 [0,1] 标量」。三个一手来源里 judge 都是**独立于被训练 policy** 的模型。没有找到「policy 给自己的 rollout 打分、输出置信度、再用 Brier 项做奖励」的先例。

调研日期：2026-12-06。每条结论都标了来源章节。标「仅见摘要」的条目没有读全文。

## 1. rubric 由谁写

| 来源 | 谁写 | 何时 | 能否看参考答案 | 规模 |
|---|---|---|---|---|
| RaR（arXiv:2507.17746, §3.2, §4.1, 附录 A.1–A.2） | LLM：Medicine 用 GPT-4o，Science 用 o3-mini | RL 之前，每题一次，之后复用 | 能。以数据集的参考答案为条件 | 每题 7–20 条 |
| RLCF（arXiv:2507.18624v2, §2） | Qwen2.5-72B-Instruct | 数据构造时，每条指令一次 | 不用参考答案。用「候选法」：小模型（Qwen2.5-0.5B/1.5B/3B/7B）生成质量不同的回答，再让 72B 写出全部失败模式 | WildChecklists 约 13 万条指令 |
| HealthBench（arXiv:2505.08775, §2） | 262 名医生 | 数据构造时 | 医生自带专业知识 | 5,000 段对话，48,562 条判据 |

RaR 的证据：生成 rubric 时看参考答案，奖励质量更高。Table 1：35.9% 对 32.0%（不看参考）。

## 2. 结构

**RaR**（§3.2, §4.4, 附录 A.6）。每条判据 = 短标题 + 一句自包含的描述（以类别开头）+ 权重。四类：

| 类别 | 含义 | 生成时权重 | RaR-Explicit 使用的权重 |
|---|---|---|---|
| Essential | 关键事实或安全检查，缺了则回答无效 | 5 | 1.0 |
| Important | 关键推理、完整性、清晰度 | 3–4 | 0.7 |
| Optional | 风格或额外深度 | 1–2 | 0.3 |
| Pitfall | 常见错误或遗漏 | −1 或 −2 | 0.9（改写成正向后计分） |

实例（附录 A.1，原文）：「Essential Criteria: The response must correctly identify and apply the formula」，标题「Bicarbonate Calculation」，w = 5。

**RLCF**（§2, Table 8）。每条判据是一个 yes/no 问题，带 0–100 的重要度权重。实例：「Is the generated text in Spanish? (weight: 100/100)」「Is the generated text a coherent and grammatically correct sentence? (weight: 75/100)」。

**HealthBench**（§2）。每条判据是一个自包含、可二元判定的要求，带 −10 到 +10 的分值。正分奖励应有内容，负分惩罚有害内容。

## 3. 逐条打分怎么执行

| 来源 | judge | 每条判据单独判定？ | 采样次数 | 输出 |
|---|---|---|---|---|
| RaR Explicit | gpt-4o-mini（policy 是 Qwen2.5-7B） | 是，每条一次调用 | 未说明 | 二元 c_j |
| RaR Implicit | gpt-4o-mini | 否。全部判据和权重一次给 judge | 未说明 | 1–10 总分，再归一化到 [0,1] |
| RLCF | Qwen2.5-72B-Instruct | 是 | **25 次，取平均**（§5.7：约 5 次保留大部分效果） | 每条 0–100；硬约束另用 verifier 程序（附录 B） |
| HealthBench | GPT-4.1 | 论文写「goes through each rubric criterion independently」 | 未说明 | 满足得满分，不满足得 0 |

- RaR 的 Implicit judge prompt（附录 A.6，原文）：system 是「You are an expert evaluator.」；user 给 `<prompt>`、`<response>`、`<rubrics>`，然后「Given the following prompt, response, and rubrics, please rate the overall quality」。输出 `{"rating": 1–10}`。prompt 里**没有**参考答案字段。但 rubric 是从参考答案生成的，可能已经编码了答案。生成 prompt 甚至指示写「Identifies (B)」这样的条目。
- HealthBench 的 judge 质量评估（§8.1, §9）：60,896 个 meta-example。GPT-4.1 的 class-balanced macro-F1 = 0.709；o4-mini 0.692；o3 0.681；GPT-4.1 mini 0.661；nano 0.580。医生之间、模型与医生之间的一致率大致在 55%–75%。
- **policy 给自己打分**：三个来源都没有这种做法。最接近的证据见 §5 第 2 条。

## 4. 聚合

- RaR Explicit（Eq. 1）：`r = Σ_j w_j c_j / Σ_j w_j`，`c_j ∈ {0,1}`。分母让不同判据数量的题目可比。每条 rollout 一个标量，GRPO，每题 16 条回答（§4.2）。
- RLCF（§3）：各条分数按重要度加权平均，得到每条回答一个 checklist 分数。只保留「至少一条判据上差异最大的 40% 回答对」做 DPO。RL 算法是 DPO，不是 GRPO（§4.1, §7）。
- HealthBench（§2, §6.8）：单条样例 `s = Σ_i b_i p_i / Σ_{p_i>0} p_i`。单条可以为负，不裁剪；全部样例平均后裁剪到 [0,1]。

## 5. 已知失效模式

1. **rubric 本身被钻空子。** RLCF（§2）：只优化 checklist 完成度时，回答开头出现大段铺垫总览。凑够判据，但不帮用户。修法：给每份 checklist 追加两条「通用要求」（合计权重 100/100）：直接回应请求、不过度扩展；语气匹配语境。
2. **自评式 judge 被说服，而不是答对。** *Convincing, Not More Correct: Self-Play Reward Hacking of Reference-Free LLM Judges*（arXiv:2607.05904v1, §5.1, Table 1–2）。设置：同一模型既生成又评判自己的回答，judge 与 policy 一起更新，用 DPO。结果（Qwen3-4B, GSM8K, 3 seeds）：judge 通过率 0.716 → 0.938，exact-match 准确率 0.209 → 0.202。错误回答的通过率 0.651 → 0.906。有效的缓解：「commit-first de-anchoring」（FPR 0.719 → 0.012）和「de-anchored reward」。无效的缓解：换更强的 judge（14B 仍接受 77%）、跨模型族 judge、solve-then-score 重算 prompt、集成。**oracle exact-match 奖励不会让 judge 分数膨胀**。论文给出的风险界：gap ≤ 1 − 准确率，所以「接近能力边界的 policy 最危险」。rubric 是论文列出的未来工作。
3. **rubric 看不见它没写的错误。** *When Rubrics Fail*（arXiv:2609.12718v2）。对「正确回答」和「注入错误的回答」成对比较，rubric 分数的 AUROC：HealthBench 0.599，LiveMedBench 0.544，HealthBench Professional 0.516。13 类错误里只有 3 类在多数配对中偏向正确回答，其余大量打平。判据越具体（直接点名被改动的事实）越好。
4. **长度偏置。** HealthBench §6.6：分数与长度的相关系数 −0.053（GPT-4o）到 0.123（o3）。
5. **判据含糊或不完整。** HealthBench §9：每例平均约 11 条判据，但不穷尽。多数判据没有第二位医生复核。
6. **固定权重脆弱。** RaR §5：固定的显式权重「brittle」，难调。
7. **小 judge 与人对齐更差。** RaR Fig. 3, Table 11。

## 6. 与置信度 / Brier 的结合

- 没有找到「把 rubric 打分当作置信度、再用 Brier 项训练」的方法。
- RLCR 论文（arXiv:2507.16806）训练置信度，但不用 rubric。`<analysis>` 只有 prompt 级的 7 条写作准则（附录 C）。见 [rlcr-paper.md](rlcr-paper.md)。
- *Rethinking Verbalized Confidence for LLM-as-a-Judge*（arXiv:2609.10996，仅见摘要）：LLM judge 的口头置信度历史上「overconfident, coarse, and prone to round-number clustering」。在 2025 后的领先模型上，口头分数优于 log-probability。加「overconfidence advisory」和「self-debate」能改善校准。不涉及训练。
- 仅见标题、未读全文：*Expert-Guided Rubrics as Dense Reward Signals for RL in Non-Verifiable Domains*（arXiv:2610.26932）；*Check Your Work: Structured Checklist Feedback*（ACL 2026，DIVA 加权）；*Learning to Judge: LLMs Designing and Applying Evaluation Rubrics*（EACL 2026 Findings）；RLRR（arXiv:2603.15646）；*Calibrating LLMs with Semantic-level Reward*（arXiv:2605.15588，提到 SaySelf 的 Brier 奖励）。

## 没找到答案的问题

- 有没有工作让被训练的 policy 自己当 rubric judge（无论是否进梯度）。
- rubric 得分（`Σ w_j c_j / Σ w_j`）对「答案正确与否」的判别力有多强。RaR / RLCF 的任务是开放式任务，没有正确性标签可比。
- 数学题上的 rubric 长什么样。三个来源分别是健康问答、通用指令跟随、健康对话。

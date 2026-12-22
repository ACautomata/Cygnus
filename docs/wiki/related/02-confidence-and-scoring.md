---
type: reference
title: 置信度训练与独立打分段
description: 固定答案后的自评训练、数值 token 目标、排序目标、采样聚合和自纠正边界。
tags: [self-evaluation, scoring-segment, confidence-elicitation, test-time-scaling]
---

# 置信度训练与独立打分段

本页围绕 ADR-0005 和 ADR-0008。核心对象是同一个 policy 在固定解题段之后给出的数值置信度。独立生成轮次不等于独立模型。多次自评也不等于独立同分布样本。

## 训练目标

### P09. 能否固定答案后优化置信度排序 {#p09}

**ORCE: Order-Aware Alignment of Verbalized Confidence in Large Language Models**. Chen Li, Xiaoling Hu, Songzhu Zheng, Jiawei Zhou, Chao Chen. [arXiv:2605.12446v1](https://arxiv.org/abs/2605.12446v1)，2026-05-12，预印本。

**方法.** 答案模型先生成答案。置信度模型再读取固定的 question-answer 对。§3.1 用同一问题 `K` 次采样的正确率 `κ_s(x)` 作为题目级可靠性代理。§3.2 用候选加入 anchor set 后的 Spearman 相关增量作为 SC 奖励。§3.3 对多个语言化置信度构造偏好对，再执行 DPO。答案参数不接收这次更新。

**论文证据.** Table 1 中 Llama-3-8B 的 MMLU accuracy 在 Vanilla 与 ORCE 都为 0.657，ECE 从 0.170 降至 0.025，Spearman 从 0.034 升至 0.477。Table 4 消融 NRD、数值距离、无生成 SC 和 SaySelf 风格目标。完整 ORCE 在该表的四个置信度指标最好。Tables 2–3 中仍有 Consistency、ConfTuner、SFT 或 CoT 在个别 ECE/AURC 上更好。

**边界.** `κ_s(x)` 是题目级目标，不证明模型能区分同一题的正确答案与错误答案。排序最优只确定严格单调变换，不确定概率刻度。有限 `K`、移动 anchor set、SFT warm start 和 DPO 近似都没有完整动力学证明。原文没有明确 confidence model 是否由 answer model 的同一 checkpoint 初始化，也没有像 ADR-0008 那样的共享权重双段联合更新。

**对 Cygnus.** 这是最接近“固定解题段后训练自评”的直接参考，但不能冒充 ADR-0008 的实现先例。可在同一保存解题段上比较 Brier 奖励和排序偏好，主指标为 held-out AUROC 与 ties。必须保留 Brier 作为概率刻度检查。若只给每题一个采样正确率目标，应把结论限制在题目级可靠性。

### P10. 能否只在置信度 token 上使用 Brier 目标 {#p10}

**ConfTuner: Training Large Language Models to Express Their Confidence Verbally**. Yibo Li, Miao Xiong, Jiaying Wu, Bryan Hooi. [arXiv:2508.18847v2](https://arxiv.org/abs/2508.18847v2)，NeurIPS 2025。

**方法.** 固定 confidence token 集合 `{0,...,N}`，在这些 token 的 logits 上重新归一化。tokenized Brier loss 为 `Σ_i q_i(y-i/N)^2`，只在置信度位置施加。Theorem 1 的目标是离条件正确率最近的离散 token。

**论文证据.** Tables 1–2 在 HotpotQA 训练和四个 OOD QA 集合上比较三个 7B/8B 模型。ConfTuner 的平均 AUROC 为 0.6740、0.6861、0.6810，均高于对应最佳 baseline 平均值。它不是每个单元格都最好，例如 Qwen GSM8K ECE 为 0.1302，LACIE 为 0.1240。Table 6 报告 2,000 条训练输入和每输入一条响应，训练时间为 4 分钟，但硬件与 baseline 协议需一并阅读。

**边界.** 固定数字 token 不是自由格式 `<confidence>` 文本。虽然 loss 只放在置信度位置，共享参数更新仍可能改变后续答案行为，不能称为冻结答案模型。理论给的是离散风险最优，不是有限数据训练保证。本页未核对到附录中的全部 accuracy 数值，因此不据此声称准确率保持。

**对 Cygnus.** 它提供一个低成本的 scoring-only 对照。可以只优化 scoring token，并将 solve loss mask 设为 0，再与 ADR-0008 的 `L_solve+λL_scoring` 比较。必须检查共享权重下常规解题准确率，不可把 mask 为 0 等同于答案分布不变。

### P11. 自反思解释和 RL 奖励如何组合 {#p11}

**SaySelf: Teaching LLMs to Express Confidence with Self-Reflective Rationales**. Tianyang Xu, Shujin Wu, Shizhe Diao, Xiaoze Liu, Xingyao Wang, Yangyi Chen, Jing Gao. [arXiv:2405.20974v3](https://arxiv.org/abs/2405.20974v3)，EMNLP 2024 Main。

**方法.** §3.1 对每题采样 100 条推理链，按语义聚类后用簇大小构造置信度标签，并由 GPT-4 总结不确定性。§3.2 Eq. 2 使用 `R=1-2(correct-confidence)^2`，再用 PPO 训练。输出还包含自反思解释。

**论文证据.** §4.2 Table 1 在 HotpotQA 和五个 OOD 集上报告最低 ECE，附录 Table 5 报告最高 AUROC，Table 2 报告任务表现大体保持。§4.3 比较 naive reward 消融。原文 Limitations 指出，推理链不忠实会传导到自反思解释。ORCE 的 Table 4 将 SaySelf 风格目标作为改编消融时，MMLU ECE 为 0.038，Spearman 为 0.449；ORCE 分别为 0.025 和 0.477。这不是原论文 SaySelf 数字。

**边界.** 训练数据构造依赖多次推理和教师生成解释。正确时高置信、错误时低置信的奖励只给方向，不自动给出概率刻度。解释看似合理也不证明它忠实于模型内部不确定性。

**对 Cygnus.** rubric analysis 和 confidence 要分别验收。可以比较“analysis 可训练”与“只训练 confidence”两臂，检查解释是否改善 AUROC，还是只增加 token 和格式失败。不能仅因解释更详细就判为更好的自省。

## 无训练读出与生成边界

### P12. 黑盒采样和语言化置信度如何互补 {#p12}

**Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs**. Miao Xiong 等. [arXiv:2306.13063v2](https://arxiv.org/abs/2306.13063v2)，ICLR 2024。

**方法.** 框架由 prompting、sampling、aggregation 三部分组成。Self-Probing 在另一个会话中评估已有答案。Consistency 计算与目标答案一致的样本比例。Avg-Conf 和 Pair-Rank 将一致性与语言化置信度结合。

**论文证据.** §5.2 的 GPT-4 GSM8K CoT 例中 accuracy 为 93.6%、ECE 为 0.064，但模型对所有样本都输出 100% 置信度，无法排序错误。Table 3 中 GPT-3.5 GSM8K 的 self-random consistency 将 AUROC 从 CoT 单样本的 54.8 提高到 92.7，ECE 从 10.1 降到 6.28。Table 8 也展示 accuracy 上升带来的 ECE 下降可伴随 AUROC 下降。Tables 5–6 的白盒 baseline 在部分任务更好，但总体没有通用赢家。

**边界.** consistency 依赖温度、采样多样性和答案等价规则。反复生成同一错误答案仍会得到高一致性。ECE 改善可能只反映 accuracy 接近恒定高置信。查询成本随样本数增长，专业知识任务仍困难。

**对 Cygnus.** 将多次 rubric 打分作为独立对照，不把平均分数的方差自动写成 `1/K`。记录 pairwise correlation、唯一置信度数、ties、AUROC、Brier 和实际生成成本。题目内多次解题采样与同一解题段的多次打分要分开。

### P13. 语义分布与单条答案概率有何不同 {#p13}

**Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation**. Lorenz Kuhn, Yarin Gal, Sebastian Farquhar. [arXiv:2302.09664v3](https://arxiv.org/abs/2302.09664v3)，ICLR 2023 Spotlight。

**方法.** 对多次生成按语义等价聚类，再计算语义熵。它衡量不同含义上的分布离散程度，不要求模型输出数值置信度。

**论文证据.** Eq. 2 将序列概率聚合到语义类，Eq. 3 在语义类上计算熵。Table 2 的 30B OPT 结果中，CoQA/TriviaQA 的 semantic-entropy AUROC 为 0.77/0.83，distinct-count AUROC 为 0.66/0.79。Figures 1–3 比较其他熵、模型规模和采样数。复现需要双向 entailment 聚类器和采样协议，不能只比较字符串重复率。

**边界.** 语义熵是分布统计量，不是指定解题段最终答案正确的概率。高度集中于一个错误语义时，熵仍可很低。方法需要多次生成和等价判断，成本与 ADR-0005 的单次按需打分不同。

**对 Cygnus.** 它适合解释采样一致性的语义等价问题，不是 rubric confidence 的直接替代。未来若加入语义一致性臂，应把聚类器版本、采样参数、每类概率和答案 correctness 一并保存。

### P14. 自评审为什么不能自动触发自纠正 {#p14}

**Large Language Models Cannot Self-Correct Reasoning Yet**. Jie Huang, Xinyun Chen, Swaroop Mishra, Huaixiu Steven Zheng, Adams Wei Yu, Xinying Song, Denny Zhou. [arXiv:2310.01798v2](https://arxiv.org/abs/2310.01798v2)，ICLR 2024。

**方法.** intrinsic self-correction 在没有外部反馈时生成反馈并修改答案。实验最多两轮修订。Oracle stopping 使用 gold correctness 保护已正确答案，不属于 intrinsic 设置。

**论文证据.** Tables 1 和 3 中所有模型与任务的第二轮 accuracy 都低于 baseline。例如 GPT-4 GSM8K 为 95.5%→91.5%→89.0%，Llama-2 CommonSenseQA 为 64.0%→37.5%→36.5%。Figure 1 显示改变答案时 correct-to-incorrect 可多于反向变化。Oracle stopping 的提升只说明外部标签阻止了错误修订。

**边界.** 论文测的是修订后的答案准确率，不是置信度校准。结论限于所测模型、prompt 和两轮协议，不否定工具、检索或外部 verifier 的帮助。

**对 Cygnus.** 打分段只报告置信度，不修改 solve segment。这是与 ADR-0005 兼容的设计。后续若用低置信触发重答，必须把它作为新干预臂，报告双向答案转移矩阵。不能把低置信自动解释为“重答会更好”。

## 本页结论

P09 和 P10 支持把 scoring-only 更新作为独立实验对象。P11 提醒解释文本需要单独评估。P12–P14 则限定了采样聚合和自纠正能支持的结论。它们共同支持 ADR-0008 的分离设计，但没有一篇直接验证本项目的共享权重、双段独立 GRPO advantage 和双请求路径迁移。

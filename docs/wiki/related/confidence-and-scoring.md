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

**对 Cygnus.** 它提供固定答案后的排序目标，P22 则更接近本项目的单 policy 两段生成协议。可在同一保存解题段上比较 Brier 奖励和排序偏好，主指标为 held-out AUROC 与 ties。必须保留 Brier 作为概率刻度检查。若只给每题一个采样正确率目标，应把结论限制在题目级可靠性。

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

### P29. 同 policy 多路径投票提供了什么基线 {#p29}

**Self-Consistency Improves Chain of Thought Reasoning in Language Models**. Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc Le, Ed H. Chi, Sharan Narang, Aakanksha Chowdhery, Denny Zhou. [arXiv:2203.11171v4](https://arxiv.org/abs/2203.11171v4)，2023-03-07，ICLR 2023。

**方法.** 从同一冻结模型采样多条 CoT，对解析后的最终答案执行未加权多数投票。主实验每题采样 40 条路径，结果取 10 次运行平均。它不需要 verifier、参数更新或置信度标签。采样过程独立不表示知识来源或错误来源独立。

**论文证据.** Table 2 中 PaLM-540B 的 GSM8K accuracy 从 greedy CoT 的 56.5% 提高到 74.4%，AQuA 从 35.8% 提高到 48.3%。Table 1 的未加权投票与 normalized weighted sum 在 GSM8K 分别为 74.4 和 74.1，SVAMP 则为 86.6 和 86.8。序列概率加权没有稳定优于普通投票。

**边界.** Figure 5 只支持一致性与准确率相关的经验观察，没有建立一致率的概率校准。共享参数会使系统错误在多数答案中重复出现。开放式答案还需要语义等价判定。多数投票提高聚合答案准确率，不等于每条推理被验证为正确。

**对 Cygnus.** I11 必须在相同采样预算下保留一致率基线。若按需 rubric confidence 不能在 AUROC 上超过一致率，就不能声称额外打分请求带来增量判别信息。一致率只能作为诊断信号，不能直接填入 Brier 或 ECE 当作已校准概率。

### P30. top-k logprob 如何用于轨迹过滤和早停 {#p30}

**Deep Think with Confidence**. Yichao Fu, Xuewei Wang, Yuandong Tian, Jiawei Zhao. [arXiv:2508.15260v1](https://arxiv.org/abs/2508.15260v1)，2025-08-21，预印本。

**方法.** DeepConf 从 top-k token logprob 计算 token、trace、滑动窗口和尾部置信分数，再做离线过滤、加权投票或在线停止。在线版用 16 条 warmup traces 设阈值，窗口为 2,048 token，并在加权投票共识达到 0.95 时停止继续采样。它没有第二轮语言化自评。

**论文证据.** Table 1 的 DeepSeek-8B/AIME24 中，Cons@512 为 86.7%，bottom-10%-group-confidence 加 top-10% trace retention 为 93.3%。该结果来自 4,096 条完整轨迹池的 64 次重采样，不表示只生成 top 10% 的成本。Table 10 的 Qwen3-8B/AIME25 在线 low 设置节省 52.7% token，accuracy 却从 82.5% 降至 78.1%。GPT-OSS-120B/AIME25 节省 84.7% token 时为 97.9%，不是离线表的 99.9%。

**边界.** logprob 分数与 0.95 投票共识都不是正确概率，论文没有 Brier、ECE 或可靠性曲线。在线方法同时使用 trace-level 早停和 problem-level 共识停止，不能把收益归给单一组件。离线过滤不节省已生成轨迹的成本。置信错误路径可能被保留，正确少数路径也可能被过滤。

**对 Cygnus.** I11 可在相同完整轨迹预算下比较 logprob 加权与 verbalized confidence 加权。在线成本必须包含 warmup、部分生成和被停止轨迹的 token。DeepConf 不替代 ADR-0005 的按需数值自评，也不支持用异步 engine 的 top-k logprob 重算 trainer ratio。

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

## 分离置信度优化

### P22. 固定答案后能否只训练置信度序列 {#p22}

**Rewarding Doubt: A Reinforcement Learning Approach to Calibrated Confidence Expression of Large Language Models**. David Bani-Harouni, Chantal Pellegrini, Paul Stangel, Ege Özsoy, Kamilia Zaripova, Nassir Navab, Matthias Keicher. [arXiv:2503.02623v6](https://arxiv.org/abs/2503.02623v6)，2026-02-28，预印本。

**方法.** 训练时先生成答案 `a`，再固定 `(q,a)` 并单独自回归生成置信度序列。MDP 状态为 `(q,a,c_1:t-1)`。PPO 只以置信度序列为优化目标，这次更新不向答案 token 传播置信奖励梯度。Eq. 1 使用 log score，答案正确时奖励 `log(p̂)`，错误时奖励 `log(1-p̂)`。实验输出 0–10 的整数置信度，再归一化计算奖励。

**论文证据.** v6 Table 1 的 TriviaQA 结果中，Rewarding Doubt 的 ECE、AUROC、accuracy 为 0.0226、0.8592、0.6309，直接 verbalization 为 0.3459、0.5858、0.6310。Trained Probe 的 ECE 更低，为 0.0189，但 AUROC 为 0.8173。Table 4 的 TriviaQA 训练后迁移并非全面提高所有指标。CommonsenseQA 上 ECE 为 0.2930，略差于 verbalization 的 0.2820；MedQA 上 ECE 从 0.4480 降至 0.1145。

**边界.** 固定答案 token 不等于冻结共享权重。后续答案生成仍可能随 LoRA 更新改变。Appendix B 的静态最优针对未裁剪的连续 log score，实际 0–10 离散输出、奖励裁剪和 PPO 训练不自动继承该最优结论。实验限于 3B–9B 模型和可判定正确性的事实问答。论文报告单次训练在一张 A40 上耗时七天，不能把 scoring-only 等同于低训练成本。

**对 Cygnus.** 这是“固定解题段、单独请求置信度、只训练 scoring token”的直接参考，与 ADR-0005 和 I02 最接近。它使用 PPO 和 log score，不是 ADR-0008 的两类独立 GRPO 行与纯 Brier reward。可复用的是实验分解，不是数值或训练收益。共享权重下仍须独立检查常规 accuracy 和两条请求路径。

### P23. 解题与置信度能否使用分离 advantage {#p23}

**Decoupling Reasoning and Confidence: Resurrecting Calibration in Reinforcement Learning from Verifiable Rewards**. Zhengzhao Ma, Xueru Wen, Boxi Cao, Yaojie Lu, Hongyu Lin, Jinglin Yang, Min He, Xianpei Han, Le Sun. [arXiv:2603.09117v3](https://arxiv.org/abs/2603.09117v3)，2026-05-27，ICML 2026。

**方法.** 同一响应写成 `[o_r <conf> o_c]`，其中 `o_r` 包含推理和答案，`o_c` 是置信度。Eq. 20 给出答案正确性奖励，Eq. 21 将组经验正确率与单样本正确性混合为 `R_IG=λR̃_G+(1−λ)R(o_r)`，主实验 `λ=0.5`。Eq. 22 的置信奖励是 `−|confidence(o_c)−R_IG|`。Eq. 23 分别标准化 reasoning 和 confidence advantage，Eq. 24 再将它们路由到对应 token。这里的 λ 混合监督目标，不是 ADR-0008 的损失权重。

**论文证据.** Table 1 的 Qwen3-8B 五个数学测试集 Overall 行中，DCPO 的 Acc、ECE、AUROC 为 60.8、0.128、0.881，RLCR 为 56.5、0.139、0.753。Table 3 去掉 decoupled optimization 后，Acc 从 60.8 降为 57.3，ECE 从 0.128 升为 0.258。该消融同时改变优化耦合方式，不能单独证明 Cygnus 的某一种 advantage 公式有效。Appendix Table 5 也有反向单元格，例如 Qwen3-14B AIME25 的 DCPO ECE 为 0.230，RLCR 为 0.228。

**边界.** DCPO 在常规响应内输出 `<conf>`，不是 ADR-0005 的按需第二次请求。它在同一响应内分离 advantage，也不是 ADR-0008 的两类独立训练行。其绝对误差目标和完整响应长度分母均不同于当前纯 Brier scoring reward 与分段 token-mean。Theorem 5.1 假设 strictly proper scoring rule，原文没有解释该假设与 Eq. 22 负绝对误差的关系，不能用定理直接证明实际实现的置信最优性。

**对 Cygnus.** P23 为 I09 提供直接动机，可将共享 advantage 与分段 advantage 作为独立变量比较。不能把 DCPO 的同响应格式加入常规解题路径，也不能把 Table 3 当作 ADR-0008 的复现证据。实验必须保持独立训练行、mask、Brier reward 和双请求评测不变，只改变 advantage 的构造。

### P27. 置信度用于停止和修订时测到了什么 {#p27}

**SVR: Self-Verifying Refinement via Joint Verdict–Confidence Reinforcement Learning for Adaptive Test-Time Compute**. Hongyu Chen, Liang Lin, Guangrun Wang. [arXiv:2607.28457v1](https://arxiv.org/abs/2607.28457v1)，2026-07-30，预印本。

**方法.** 每轮同一 policy 生成 reasoning、answer、verdict 和 confidence。只有 verdict 为 Correct 且 confidence 至少为 `γ=0.85` 时才提前停止，否则继续检查或修订答案。训练把三轮 solve、verify 和 format reward 合成 trajectory return，再只对最终 completion 的全部 token 施加策略梯度。前面的轮次提供上下文并影响 return，不形成独立训练行。

**论文证据.** Table 1 中 SVR 的 All-7/Math-5 accuracy 为 0.563/0.458，GRPO-MT 为 0.464/0.364。Table 3 去掉 verification rewards 后，Brier 从 0.271 变为 0.288，accuracy 降为 0.528/0.415。Table 2 的 Maj@10 accuracy 为 0.564/0.460，与 SVR 接近，但 token 用量约为两倍。主设置的 premature-stop error 在 All-7 和 Math-5 上仍占全样本 29.9% 和 37.0%。

**边界.** 复合奖励同时优化答案、错误检测和停止准备，不是纯概率校准目标。Brier 改善不能替代 ECE 或可靠性分桶。阈值扫描非单调，直接移植 `0.85` 没有依据。Maj@10 使用独立温度采样，SVR 使用历史相关的 greedy 轨迹，成本与准确率差异不能全部归因于置信控制。三个 checkpoint 不足以支持正式显著性结论。

**对 Cygnus.** P27 只支持将 confidence-triggered refinement 或早停作为独立干预臂，不支持修改 ADR-0008 的固定解题段打分。若试验该扩展，应保存双向答案转移、错误停止率、实际轮数和 prompt 加 completion token。低置信触发重答仍需遵守 P14 的答案保留检查。

## 本页结论

P09、P10 和 P22 支持把 scoring-only 更新作为独立实验对象。P23 支持将 reasoning 与 confidence 的 advantage 分开测量，但其同响应结构不等同于 ADR-0008。P11 提醒解释文本需要单独评估。P12–P14 和 P27 限定了采样聚合、自纠正和自适应停止能支持的结论。这些论文没有直接验证本项目的共享权重、两类独立训练行、纯 Brier scoring reward 和双请求路径迁移。

---
type: reference
title: 奖励函数与校准指标
description: RLCR 奖励的后续研究、非语言化置信度、语言忠实性，以及 ECE 的测量边界。
tags: [reward-function, proper-scoring-rule, verbalized-confidence, ece]
---

# 奖励函数与校准指标

本页回答三个问题。奖励是否同时鼓励答对和诚实报告。语言化置信度与模型内部概率是否相同。ECE 能否独立承担验收判据。

## 奖励设计

### P01. 奖励函数能否避免故意答错 {#p01}

**On the effectiveness of reward functions in reinforcement learning for confidence calibration of large language models**. Chee Heng Tan, Zhuoyi Lin, Mehul Motani, Wee Sun Lee. [arXiv:2607.04332v2](https://arxiv.org/abs/2607.04332v2)，2026-10-06，80 页预印本。

**方法.** 论文把正确和错误答案的奖励分别写成 `f(c)` 与 `g(c)`，再要求解释方向、proper scoring 和 best-effort 三个条件。第三个条件要求校准后的最优期望奖励随真实正确率上升。Theorem 1 给出弱和严格 non-hackable 的充要形式。Theorem 2 用风险权重积分构造奖励。Theorem 3 讨论高估与低估惩罚的不对称性。

Brier-1 对应 `f(c)=1-(1-c)^2`、`g(c)=-c^2`。它与 RLCR 的正确性加 Brier 形式相同。纯 Brier score 不包含独立的正确性奖励，不能混作同一臂。

**论文证据.** Table 2 在 Qwen2.5-3B、HotpotQA、HotpotQA-Modified、BigMath 和 DeepMath-103K 上比较多臂。纯 Log Loss 与纯 Brier Score 的准确率接近零。Brier-2 在 HotpotQA-Modified 的 easy/medium/hard 上为 0.5296/0.2323/0.0958，而 correctness-only 为 0.6273/0.4250/0.2100。Brier-1 为 0.6317/0.4184/0.2028。Figure 3 报告不同奖励的高估和低估偏差谱系。实验使用 Dr. GRPO 或 DAPO，不使用组标准差归一化。

**边界.** non-hackable 是期望奖励性质，不保证有限 RL 收敛或准确率保持。Brier-log Hybrid 虽满足该性质，在 DeepMath 上仍明显退化。正确性判分噪声、部分正确和真实 abstention 语义仍未解决。原文 Table 2 的难度分解能显示退化集中在哪里，但不能仅据此证明每次错误都是故意作弊。

**对 Cygnus.** 这是 ADR-0007 危害区之外必须收录的直接后续。新项目臂不能只报 ECE 和平均奖励。它还应按难度报告 accuracy、abstain/Unknown 率、低置信错误率，并检查 `f(c)` 与 `g(c)` 是否允许低正确率高奖励。将 P01 的新奖励形式用于本项目前，需另立主张记录和 Lean 证明。本页不把这些形式标记为已证明。

### P02. 参考正确率能否稳定校准训练 {#p02}

**Scaling with Confidence: Calibrating Confidence of LLMs for Adaptive Test Time Scaling**. Xuqing Yang, Yi Yuan, Shanzhe Lei, Xuhong Wang. [arXiv:2607.01612v1](https://arxiv.org/abs/2607.01612v1)，2026-07-02，预印本。

**方法.** C3RL 将正确性、阈值式校准和 reference-accuracy 奖励相加。参考值来自 base model 对每题 10 次采样的经验正确率。置信度为 1 到 10 的整数，5 是确定与不确定的分界。CAS 按答案聚合频率和置信度，并用前两名分数决定何时停止采样。

**论文证据.** Table 1 的 Qwen ID 结果中，C3RL 为 accuracy 64.4%、AUROC 0.748、ECE 0.076，RLCR 为 65.1%、0.751、0.109，RLVR 为 66.6%、0.514、0.285。Table 2 的多数据均值支持联合权衡改善，但不是每项都最佳。Table 12 显示把 reference 项直接加到 RLCR 并不能复现 C3RL。Table 3 在 accuracy-matched 设置下比较 CAS 与 Adaptive Consistency，OOD text 的平均采样数为 5.19 对 12.87。

**边界.** reference 项依赖 base model 的十次采样，训练数据标签有采样误差。CAS 的预算实验集中在一个 C3RL Qwen 模型。原文附录的 reward 缩放与主文简化公式不同，CAS 在只有一个候选答案时的第二名定义也不完整。阈值式校准不是 Brier properness 的替代品。

**对 Cygnus.** 可借鉴“题目参考难度”作为分层变量，不应先把它作为奖励。先检查 mixed-group 比例和 conditional AUROC 是否随参考正确率变化。若做 C3RL 臂，必须同时保留 RLCR、RLCR+reference、C3RL 三个对照，才能分离阈值奖励和参考项。

### P03. 序列概率能否替代语言化置信度 {#p03}

**C²GSPG: Confidence-calibrated Group Sequence Policy Gradient towards Self-aware Reasoning**. Haotian Liu, Shuo Wang, Hongteng Xu. [arXiv:2509.23129v2](https://arxiv.org/abs/2509.23129v2)，2025-12-23，预印本。

**方法.** 置信度不是模型输出的数字，而是整条序列概率的几何平均 `c=π(y|x)^(1/|y|)`。Eq. 6 将序列策略目标与 BCE 校准项组合。Proposition 3.1 只在二元奖励等前提下证明两项同号。非二元奖励在 Eq. 10 中经 sigmoid 归一化，并用符号门关闭冲突的校准项。

**论文证据.** K&K 的 Table 结果显示完整方法相对消融有收益。数学实验中，Qwen2.5-Math-1.5B 的 `β=0.01` 给出最高 accuracy 44.61%，但 BS/ECE 为 0.484/0.491。`β=0.5` 给出最好 BS/ECE 0.463/0.464，accuracy 降至 43.44%。这是准确率和校准的权衡，不是同时取得最优。

**边界.** 几何平均序列概率不是候选答案集合上的归一化概率，也不是 ADR-0005 的按需语言化自评。非二元情况没有同号定理，符号门只是冲突处理。数学训练与测试的校准差距和 OOD 稳健性仍未解决。

**对 Cygnus.** 它适合作为独立 confidence source 的对照，不适合直接替换 rubric 分数。比较时保持答案文本相同，报告语言化置信度与序列概率的相关性、AUROC、Brier 和长度分层结果。该对照也检验共享参数下“自评”与“生成分布尖锐度”是否为同一对象。

### P31. 正确性锚定的 Brier 代理能否同时保住准确率 {#p31}

**The Confidence Dichotomy: Analyzing and Mitigating Miscalibration in Tool-Use Agents**. Xuan 等. [arXiv:2601.07264v1](https://arxiv.org/abs/2601.07264v1)，2026-01-12，ACL 2026。

**方法.** 论文提出 margin-separated confidence reward（MSCR）。答对分支为 `1 + β₁(1 − (1 − q)²)`，答错分支为 `−β₂ q²`；对称情形 β₁ = β₂ = β 等价于 `(1+β)c − β(c−q)²`。论文同时比较 weighted Brier `c − λ(c−q)²`，并在附录给出间距引理：weighted Brier 的间距为 `1 − λ`，对称 MSCR 的间距为 `1`（与 β 无关）。注意非对称 β₁ ≠ β₂ 时最优报告一般偏离真实正确率 `p`，不再满足 properness。

**论文证据.** Table 2 在 Qwen2.5-3B/7B 与 Qwen3-4B、NQ/HotpotQA/SimpleQA-verified 上对照。Qwen2.5-3B NQ 是代表性一列：weighted Brier λ=1 的 accuracy 为 22.3、ECE 0.091；λ=1/3 为 44.5、ECE 0.307；MSCR（β₁=β₂=0.5）为 45.5、ECE 0.303、Brier 0.303、AUROC 0.699（baseline accuracy 43.1）。多数设置中 MSCR 准确率高于 λ=1/3 臂，且 MSCR 各 β 变体在消融中较稳定。

**边界.** 与 P01 一样，间距与 properness 是固定信息状态下的期望奖励性质；论文的准确率结果是其模型、数据与训练协议下的经验观察。任意联合策略族之间的准确率排序不被任何“正确性线性项 + 严格 proper 评分项”保证（本仓库 CS12 给出 Lean 反例）。

**对 Cygnus.** 已由 `proofs/Frontier/Audit/CalibrationSurrogate.lean` 形式化（CS1–CS13，详见 `docs/wiki/research/calibration-surrogate-reward.md`）。Cygnus 论文代码奖励 `1 + c/2 − (1+w)(c−q)²/2` 的正确性间距为 `−w/2`：w > 0 是 T3 已否决方向，w = 0 为零间距（P01 / Eq. 8），w = −2/3（`brier_coefficient = 1/6`）等价于对称 MSCR β=1/2 与 weighted Brier λ=1/3，是待检验的单因素实验臂；本次未修改默认奖励或运行训练。

## 置信度对象与指标

### P04. 语言化概率和 token 条件概率是否等价 {#p04}

**Just Ask for Calibration: Strategies for Eliciting Calibrated Confidence Scores from Language Models Fine-Tuned with Human Feedback**. Katherine Tian 等. [arXiv:2305.14975v2](https://arxiv.org/abs/2305.14975v2)，EMNLP 2023。

**方法.** 论文比较采样标签概率、P(True)、一次或两轮语言化数值置信度、语言化程度词和 post-hoc 映射。两轮方法先回答，再在下一轮评估先前答案。上下文没有清空，模型也不是独立 judge。

**论文证据.** Tables 1–5 覆盖 TriviaQA、SciQ、TruthfulQA 和五个模型。GPT-4 的 top-4 verbalized confidence 在三个集合上的 ECE 为 0.041/0.056/0.198，label probability 为 0.078/0.219/0.445。Llama 的结果不统一，语言化方法在部分指标上改善 ECE，却降低 selective AUC 或提高 Brier。原文明确提醒 ECE 不含区分度。

**边界.** 任务是短答案事实问答，不是长推理。判分使用 LLM semantic equivalence。模型版本较旧，prompt 形式对结果影响很大。ECE、Brier 和 selective AUC 的方向可以不同。

**对 Cygnus.** ADR-0005 的两轮 rubric 与 ADR-0008 的训练同款 prompt 应分别评测。不能把 logprob baseline 的失效当作语言化自评也失效，也不能把第二轮生成称为独立验证器。至少保留 AUROC、Brier 和 coverage-risk 曲线。

### P05. P(True)、P(IK) 与候选答案自评有何区别 {#p05}

**Language Models (Mostly) Know What They Know**. Saurav Kadavath 等. [arXiv:2207.05221v4](https://arxiv.org/abs/2207.05221v4)，2022-11-21，预印本。

**方法.** P(True) 评估一个已给答案为真的概率。P(IK) 在没有候选答案时预测模型能否答对问题，并由额外 value head 训练。sample-assisted P(True) 让同一模型先看多个样本，再判断指定答案。额外样本不是独立外部证据。

**论文证据.** §4.1 和 Figures 28–32 显示 zero-shot 自评常接近 50%，few-shot 对校准的帮助比对 AUROC 更稳定。§4.2、Figures 10–11 显示比较样本对短答案任务更有帮助，对 Codex 和 GSM8K 较小。Table 1 显示 P(IK) 的 OOD 校准远弱于 ID，扩大训练任务后明显改善。

**边界.** P(IK) 的条件对象包含 prompt 和采样温度，不能当作模型固有的“知识概率”。P(True) 与 P(IK) 不是同一个量。自评筛选只提高保留子集的准确率，不会自动改善全部答案。

**对 Cygnus.** 数据记录必须区分“这条解题段正确的概率”和“这道题能答对的概率”。ORCE 类题目级目标也不能冒充答案级目标。多样本辅助可以作为一个单独臂，与单条固定解题段的 rubric 对照。

### P06. 自信措辞能否代表正确率校准 {#p06}

**Can Large Language Models Faithfully Express Their Intrinsic Uncertainty in Words?** Gal Yona, Roee Aharoni, Mor Geva. [arXiv:2405.16908v2](https://arxiv.org/abs/2405.16908v2)，EMNLP 2024 Main。

**方法.** faithfulness 比较语言断言的 decisiveness 与模型多次采样的非矛盾一致度。它同时惩罚过度和不足的 hedging。这里没有用 gold correctness 计算数值概率校准。

**论文证据.** 实验覆盖 PopQA、NQ 和五个闭源模型。最佳 cMFG 为 Gemini Ultra 在 PopQA 的 0.70，以及 GPT-4 在 PopQA 的 0.63。prompt 能改变措辞，但 decisiveness 与采样一致度的相关性仍弱。

**边界.** 一致的错误答案可以得到高 faithfulness。该指标不是 Brier、ECE 或 AUROC。测量依赖 20 次采样和 Gemini Ultra judge，也排除了 abstention，且各方法拒答率不同。

**对 Cygnus.** rubric 的 analysis 不能因出现“我不确定”就被当作低置信证据。应分别保存语言 hedging、数值 confidence 和 outcome。若未来把 hedging 纳入奖励，它是另一项目标，不能与概率型校准混称。

### P07. 为什么 ECE 不能单独决定方法优劣 {#p07}

**Measuring Calibration in Deep Learning**. Jeremy Nixon 等. [arXiv:1904.01685v2](https://arxiv.org/abs/1904.01685v2)，2020-08-07，预印本。

**方法.** 论文系统改变 binning、类别条件、阈值和 L1/L2 距离。等宽 ECE 使用固定区间，ACE 按排序构造近似等量区间。Figure 4 展示同一 bin 内高估和低估相互抵消的例子。

**论文证据.** Table 5 中 32 种校准指标会改变 recalibration 方法的排序。§5.3 的一个 bin-count 实验里，adaptive 指标的平均排序相关为 0.5927，even-bin 为 0.3677。Table 4 的另一组模型排序却给出混合结果，不支持把 ACE 宣称为无条件更优。

**边界.** 原实验是图像分类，不是 LLM 置信度。其二分类实现常用最大类别概率，值不低于 0.5，与 Cygnus 的答案正确概率 `[0,1]` 不同。class-conditional 建议不能直接照搬到单条二值 outcome 流。

**对 Cygnus.** 保留当前 `Calibrator` 的 10 个等宽 bin 作为 RLCR 对齐指标，再增加 bin 数敏感性、每 bin 样本数、signed calibration bias 和 reliability 数据。新增指标不能替换旧口径后回头宣称改善。`docs/wiki/research/ticket-10-health-diagnosis-2026-12-11.md` 已要求同时看 AUROC 和 ties。

### P08. 能否减少手工分箱对结论的影响 {#p08}

**Smooth ECE: Principled Reliability Diagrams via Kernel Smoothing**. Jarosław Błasiok, Preetum Nakkiran. [arXiv:2309.12236v1](https://arxiv.org/abs/2309.12236v1)，2023-09-21，预印本。

**方法.** SmoothECE 用 RBF kernel 平滑观测，再计算校准误差。它避免硬分箱边界的不连续，并将 reliability diagram 与数值指标对应。

**论文证据.** 原文在其带宽选择条件下证明 well-behavedness 和 consistency，并提供 `relplot` 实现。该结论是 SmoothECE 自身的统计性质，不是对所有 binned ECE 的否定。

**边界.** 本库没有复现其证明或包实现。RBF 平滑也引入带宽和边界行为。它不提供 AUROC，也不能修复 outcome 标签错误或采样偏差。

**对 Cygnus.** 可作为固定 ECE 之外的敏感性分析，不宜直接替换主指标。先在同一份保存 rollout 上比较等宽 ECE、等量分箱和 SmoothECE 的排序是否一致。若要引入新指标实现，需按 `verify-calibration-metrics` 的范围验证定义与边界。

### P25. ECE 的不连续性是否要求 logit 平滑 {#p25}

**How Flawed Is ECE? An Analysis via Logit Smoothing**. Muthu Chidambaram, Holden Lee, Colin McSwiggen, Semon Rezchikov. [arXiv:2402.10046v2](https://arxiv.org/abs/2402.10046v2)，2024-06-03，ICML 2024，PMLR 235。

**方法.** 论文把预测写成 `g=ρ∘h`，在 logit `h` 上加独立连续噪声，再用 sigmoid 映回 `[0,1]`。LS-ECE 对平滑后的预测估计校准残差。Theorem 4.5 在噪声密度连续几乎处处等条件下，给出总体 LS-ECE 对 logit 的 `L∞` 连续性。

**论文证据.** §3 的两点构造从常数 0.5 的校准预测器出发，对两个输入施加任意小的相反扰动，可使 ECE 跳到接近 0.5。Figure 2 的分箱 ECE 随 bin 数奇偶在约 0 和 0.5 之间振荡，LS-ECE 较稳定。反面证据同样重要。Figures 3–4 的 CIFAR 和 ImageNet 实验中，普通 ECE、LS-ECE 和 SmoothECE 接近，模型排序也较稳定。

**边界.** 连续性定理属于总体 LS-ECE，不属于普通 ECE。Theorem 5.4 在噪声趋零及额外密度条件下才恢复普通 ECE。数值置信度可以经 inverse sigmoid 变为标量 logit，不需要神经网络原始 logits，但离散并列、端点 0/1 和噪声尺度仍需单独处理。原文没有语言化置信度实验。

**对 Cygnus.** 当 ECE 接近、置信度大量并列或出现端点坍缩时，可增加 LS-ECE 作为敏感性检查。它与 P08 的 SmoothECE 使用不同平滑位置，不能混称。该检查不改变 I08 的固定 ECE 主口径，也不能替代 AUROC 和 Brier。

### P26. 独立 correctness probe 能否提供额外诊断 {#p26}

**Large Language Models Must Be Taught to Know What They Don't Know**. Sanyam Kapoor, Nate Gruver, Manley Roberts, Katherine Collins, Arka Pal, Umang Bhatt, Adrian Weller, Samuel Dooley, Micah Goldblum, Andrew Gordon Wilson. [arXiv:2406.08391v3](https://arxiv.org/abs/2406.08391v3)，2025-08-17，NeurIPS 2024 camera-ready。

**方法.** 论文用已生成答案的 correctness 标签训练独立 `P(correct)` 估计器。Probe 读取 answer model 的最后一层特征，base LLM 冻结。LoRA + Prompt 则把正确性判断改成二选一回答。独立参数不等于独立信息，因为 probe 仍依赖 answer model 的表示。

**论文证据.** Appendix F Table 3 的 62 道 LeetCode Easy OOD 测试中，LoRA + Prompt 使三个模型的 AUROC 都从 47.1%–66.2% 提高到 70.2%–85.1%。ECE 并非同步改善。LLaMA-2-7B 从 41.0% 变为 46.4%，Mistral-7B-Instruct 从 52.7% 变为 56.1%；只有 Mistral-7B 从 70.2% 改善到 21.4%。Table 2 还显示 GPT-3.5 judge 估计的 accuracy 与人工结果平均相差 8.7 个百分点。

**边界.** 论文训练的是外部答案正确性预测器，不是 policy 自己输出的数值置信度。跨模型和外部 embedding 结果说明高分 probe 不证明模型具有相应的自我知识。开放式问答的 judge 误差会同时影响训练标签和评测。代码 OOD 的 62 条样本很小，不能据此宣称普遍迁移。

**对 Cygnus.** P26 为 I10 提供诊断对照。可将外部 embedding 或另一模型的 correctness probe 与 policy verbalized confidence 在相同保存答案上比较。它不能替代 ADR-0005 的 policy 自评。若外部 probe 的 AUROC 更高，只能说明外部信号更充分，不能写成 policy 更了解自身。

## 本页结论

奖励形状的静态性质、语言化读出的语义和校准指标的估计误差是三层不同问题。一个臂即使满足 properness，也可能在有限训练中退化。一个模型即使 ECE 很低，也可能不能识别错误。P25 和 P26 进一步表明，指标平滑与外部 probe 都是诊断手段，不是训练目标的替代。改进索引因此把奖励形状、估计器和报告协议分开设计。

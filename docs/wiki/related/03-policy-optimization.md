---
type: reference
title: GRPO、估计器与异步策略优化
description: 组内基线、归一化、零优势组、序列重要性比和 rollout/trainer 失配的一手论文。
tags: [grpo, rloo, off-policy, importance-sampling, rollout]
---

# GRPO、估计器与异步策略优化

本页把四个容易混用的改动分开。baseline 决定中心化方式。组标准差和 token 分母决定样本权重。重要性比和 clipping 决定新旧策略差异如何处理。权重刷新和推理引擎差异决定 rollout 与 trainer 的失配来源。

## 组内估计与归一化

### P15. 为什么 LOO 基线不同于 self-inclusive 组均值 {#p15}

**Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs**. Arash Ahmadian 等. [arXiv:2402.14740v2](https://arxiv.org/abs/2402.14740v2)，2024-02-26，预印本。

**方法.** RLOO 将完整生成视为一个动作。对同一 prompt 的 `k` 个独立样本，样本 `i` 的 baseline 是其余 `k-1` 个奖励的均值。公式不含组标准差，也不含 PPO clipping。KL 仍在 reward 内。其无偏性依赖 on-policy、样本独立和 baseline 不含当前样本。

**论文证据.** Figures 1–2 比较 PPO 组件和 RLOO，RLOO 在所测训练 reward 曲线上领先。Table 1 的 RLOO `k=4` win rate 在 TL;DR、HH/Pythia、HH/Llama 分别为 77.9、43.7、64.1，PPO 为 67.6、29.2、32.0。Figure 4 用总样本数比较采样效率。Table 2 报告 reward variance 与生成多样性。

**边界.** 实验是两个 RLHF 数据集和约 7B 模型，win rate 由 GPT-4 模拟，不是 RLVR 数学训练。论文未测试 token 级部分完成 RLOO，也未研究 reward overoptimization。RLOO 的论文结果不能直接证明在异步或相关打分组中仍无偏。

**对 Cygnus.** #125 已在声明有限环境中由 Lean 和精确复算支持 LOO 相对 self-inclusive 的修正。本页的外部论文只提供通用定义与经验背景。将 RLOO 用于 scoring segment 时，仍需固定同题、同段类型的独立 rollout，并检查无效段的 mask 是否破坏定义。

### P16. GRPO 原始目标包含哪些组成部分 {#p16}

**DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models**. Zhihong Shao 等. [arXiv:2402.03300v3](https://arxiv.org/abs/2402.03300v3)，2024-04-27，预印本。

**方法.** §4.1 Eq. 3 用同题组内奖励构造相对 advantage，省去 PPO critic。原始目标含每响应 token 平均、组标准差归一化、PPO ratio clipping 和 reference KL。后续算法只修改其中一部分时，应明确保留哪些项。

**论文证据.** §4.2 将 DeepSeekMath 的数学能力与数据、继续训练和 GRPO 结合报告。主实验没有单独消融 clipping、KL、长度归一化等目标组件。Discussion 只部分比较 online sampling、group-relative gradient 和 outcome/process supervision。

**边界.** 本条目用于公式基线，不用其最终数学分数判断 GRPO 与其他框架的优劣。也不能把 GRPO 的组均值误写成 LOO。

**对 Cygnus.** 配置和报告需要把 baseline、std normalization、token loss normalization、ratio clipping、KL 和 rollout correction 分列。一个名为“GRPO”的配置不足以重建实验。

### P17. 标准差和响应长度分母会改变什么 {#p17}

**Understanding R1-Zero-Like Training: A Critical Perspective**. Zichen Liu 等. [arXiv:2503.20783v2](https://arxiv.org/abs/2503.20783v2)，2025-10-06，预印本。

**方法.** §3.1 Eq. 3 写出 GRPO 的响应长度归一化和组标准差归一化。Dr. GRPO 删除这两项，保留组均值 baseline、ratio 和 clipping。Appendix A 将未除标准差的组均值优势与 RLOO 联系起来。代码还需用固定 token 分母，不能只改公式文本。

**论文证据.** Figure 5 比较 GRPO 和 Dr. GRPO，后者抑制错误响应长度增长。Figure 8 分离删除 length normalization 和 std normalization，前者对响应长度影响更直接。Figure 9 用三次独立运行比较完整方法，但不能把收益唯一归因于某个组件。

**边界.** 困难度加权的机制主要由公式和示意图说明，缺少直接的难度分层测量。实验限于指定模型、模板、数学数据和二值 verifier reward。Dr. GRPO 并不保证消除所有长度增长，也不修复 self-inclusive baseline 的全部有限样本问题。

**对 Cygnus.** ADR-0008 当前定义的是分段 GRPO，不应擅自改名为 Dr. GRPO。若 scoring 组高比例同奖励，std normalization 会让小差异被放大或产生零优势。先报告每段的有效 token 分母、组标准差、唯一 confidence 数和非零 advantage 比例，再决定是否新增 Dr. GRPO 臂。

### P18. DAPO 的四项改动分别解决什么 {#p18}

**DAPO: An Open-Source LLM Reinforcement Learning System at Scale**. Qiying Yu 等. [arXiv:2503.14476v2](https://arxiv.org/abs/2503.14476v2)，2025-05-20，预印本。

**方法.** Clip-Higher 解耦上下 clipping 界。Dynamic Sampling 过滤全对或全错的组，直到保留混合组。Token-Level Loss 除以组内总 token 数，而不是每条响应先取均值。Overlong Reward Shaping 包含截断样本 loss mask 和软长度惩罚。

**论文证据.** Table 1 是累进消融，naive GRPO 的 AIME24 avg@32 为 30，逐步加入各组件后到 50。Dynamic Sampling 在该顺序中对应 42→50。Figure 6 展示其训练效率。由于各行累加组件，这些差值不是完全独立的单因素效应。

**边界.** 实验主要是 Qwen2.5-32B 数学训练和 AIME。Dynamic Sampling 改变实际采样成本和题目分布，固定步数不等于固定计算预算。全同 confidence 的 scoring 组不必然是全对或全错答案组，过滤条件要按段类型重新定义。过高和过低 entropy 都不是单独的健康目标。

**对 Cygnus.** ADR-0008 已要求保留无效打分段并记录零优势，不能用 Dynamic Sampling 静默删除它们。若要试验过滤，必须同时报告被过滤组、额外生成量、有效 token 和 held-out AUROC。无效格式段的 mask 规则与全同有效奖励组也应分开。

## 序列比与失配

### P19. GSPO 改的是重要性比，不是组奖励归一化 {#p19}

**Group Sequence Policy Optimization**. Chujie Zheng 等. [arXiv:2507.18071v2](https://arxiv.org/abs/2507.18071v2)，2025-07-28，预印本。

**方法.** Eq. 7 定义长度归一化的序列重要性比，即 token ratio 的几何平均。Eq. 5 在响应级执行 clipping 和优化。Eq. 6 仍是 GRPO 的组均值与组标准差 advantage。未裁剪梯度中，同一响应的 token 共用序列级因子。

**论文证据.** Figure 1 在 Qwen3-30B-A3B cold-start MoE 上报告比调参 GRPO 更稳定和更好的训练曲线。Figure 2 报告 clipped-token fraction 的数量级差异。Figure 3 讨论 Routing Replay。GSPO 与 GRPO 的 clipping 数值范围不可直接互换。

**边界.** 主要证据是一个 MoE 模型和三项 benchmark，正文没有给出全部数值表。理论梯度推导省略 clipping，基础设施简化也未单独实验。GSPO 不解决零优势组，也不替代 Dr. GRPO 的归一化修改。

**对 Cygnus.** 它适合作为独立优化臂，不适合与 ADR-0008 的分段 advantage 改动捆绑验收。先在同一段类型上比较序列级和 token 级 ratio，再分别记录段长、ratio、clip fraction、ESS 和优势分布。

### P20. 引擎失配和策略滞后为什么需要不同处理 {#p20}

**Rethinking Training-Inference Mismatch in LLM Reinforcement Learning: Where It Arises and How to Correct It**. Tianrun Yu 等. [arXiv:2609.32444v1](https://arxiv.org/abs/2609.32444v1)，2026-09-26，预印本。

**方法.** 论文研究 inference engine 与 trainer 对同一 token 给出不同概率的问题。Calibrated Importance Sampling 用 log-odds displacement 模型，让高置信 token 使用更严格的 ratio 上界。它讨论 TIS 的截断偏差，而不是只比较 ratio 均值。

**论文证据.** 原文在三个 MoE 模型和五个数学 benchmark 上比较多种 baseline，报告各模型的五集平均最佳。诊断显示低置信 token 的截断偏差较小，并发现向上裁剪小 importance weight 会降低 held-out accuracy。

**边界.** 方法假设和实验围绕引擎差异、MoE 和数学任务。不能把这一结果推广为所有异步滞后的通用修复，也不能用平均 ratio 接近 1 排除尾部失配。

**对 Cygnus.** 异步实验要分别记录 rollout engine 版本、量化精度、trainer old logprob 和 sampled-token rollout logprob。诊断应包含 ratio 分位数、尾部截断率、ESS 和按置信度分桶的 log-odds 差，而不是只看均值。

### P21. 何时刷新权重，何时开启截断 {#p21}

**Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning**. Runguo Li, Dezhen Lu, Lingxiang Gao. [arXiv:2612.02058v2](https://arxiv.org/abs/2612.02058v2)，2026-12-07，预印本。

**方法.** 论文把失配分为 policy lag 与 engine discrepancy。Theorem 3.3 在固定 prefix、centered estimator、有界 value 和权重上界等条件下给出 leaked mass 的 worst-case bias floor。GRACE 用刷新时的 leak 作为引擎分量，用后续 leak 增长触发刷新，并在引擎差异存在时开启 TIS。

**论文证据.** Table 2 覆盖 stale、quantized、FP8/NVFP4 asynchronous 等九种设置。GRACE 在所比较 correction 中各列最高。四个异步列中，相对 DLC 的平均优势只有 0.3，`p=0.28`，不能称为显著。Figure 4 和 Tables 5–7 比较刷新触发。异步 MATH 实验仍用固定每四步刷新，没有验证动态刷新触发。

**边界.** leak 定理是固定 prefix 的 worst-case 结论，不覆盖 prefix distribution shift。仅有 engine top-k logprob 不能恢复 trainer ratio；还需要相同历史权重下、相同 prefix 的 trainer logits。top-k tail 聚合给的是下界近似。gate 是反应式的，部分 8B run 在开启前已经 sharpen。

**对 Cygnus.** 这是 #133 异步验收的直接诊断参考，不是要求立刻实现 GRACE。最小改进是保存刷新步、rollout weight step、trainer weight step、引擎配置和必要 logprob，再区分滞后与引擎差异。任何动态刷新臂需单独报告吞吐、刷新次数和 accuracy，并执行数值协议与变更影响审计。

## 零方差组

### P24. 能否保留零方差组并重塑 advantage {#p24}

**No Prompt Left Behind: Exploiting Zero-Variance Prompts in LLM Reinforcement Learning via Entropy-Guided Advantage Shaping**. Thanh-Long V. Le, Myeongho Jeon, Kim Vu, Viet Lai, Eunho Yang. [arXiv:2509.21880v3](https://arxiv.org/abs/2509.21880v3)，2026-02-09，ICLR 2026。

**方法.** RL-ZVP 保留 reward 标准差为零的组和已生成 rollout，不像 Dynamic Sampling 那样过滤。Eq. 5 对 `R_i>0` 的响应使用 `αH_i,t`，对 `R_i≤0` 的响应使用 `−α(H_i,max−H_i,t)`。token entropy 被 detach，只决定 advantage 的逐 token 大小。非零方差组仍使用原始 GRPO。

**论文证据.** Table 2 中，Qwen3-1.7B 和 Qwen3-8B 相对 GRPO 的平均 Acc@8 分别增加 2.84 和 5.15，平均 Pass@8 分别增加 4.62 和 3.95。去掉 entropy scaling 的小模型消融接近 GRPO。Table 1 显示，匹配 gradient steps 时 GRPO-DS 在两种规模分别使用 2.45 和 5.29 倍 rollout。RL-ZVP 本身不减少生成成本。

**边界.** 主结果围绕最大 8B 模型和二值可验证奖励。作者将 graded or ambiguous feedback 列为未解决问题，也未证明置信度校准收益。主表混合 best checkpoint 与 final checkpoint，也没有多 seed 方差。更关键的是，分支符号只看 reward 正负，不看 outcome。对 Cygnus 非负的 `1−(o−q)^2`，全错高置信组也会进入正分支。若同一置信度同时对应正确和错误答案，组内同奖励也会被统一正向强化。

**对 Cygnus.** P24 是 I04 在“丢弃零方差组”之外的另一种候选，但不能原样套用。任何 scoring 试验都要先按 outcome、格式失败和同置信度拆分零方差原因。若保留熵塑形，方向必须另由明确的 correctness 规则定义，并单独处理混合 correctness 的同奖励组。ADR-0008 的无效段审计行不能删除。

### P28. 异步目标为何需要三个 policy 分布 {#p28}

**AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning**. Wei Fu, Jiaxuan Gao, Xujie Shen, Chen Zhu, Zhiyu Mei, Chuyi He, Shusheng Xu, Guo Wei, Jun Mei, Jiashu Wang, Tongkai Yang, Binhang Yuan, Yi Wu. [arXiv:2505.24298v5](https://arxiv.org/abs/2505.24298v5)，2026-03-02，预印本。

**方法.** §5.1 用 `η` 限制 training batch 的最大 staleness，单位是 training step。§5.2 Eqs. 4–5 将 behavior、proximal 和 current policy 分开。外部 `π_prox/π_behav` 修正采样陈旧，内部 `π_θ/π_prox` 执行 PPO clipping。proximal policy 使用每次 model update 前的参数，并在 global batch 到达时重算 token probability。§5.2 的 behavior-policy 命题只把多权重分段生成的轨迹表示成一个 behavior policy，不证明无偏梯度或收敛。

**论文证据.** Table 2 的 1.5B 数学实验中，`η=4` 时 decoupled PPO 使 AIME24 从 23.3 提高到 42.2，接近零陈旧 oracle 的 42.0。无限陈旧时仍为 36.9，低于 oracle。Table 1 的 1.5B AIME24 中，异步 AReaL 为 42.2、14.8 小时，同步 AReaL 为 42.0、41.0 小时。其他规模的加速为 1.64–2.27 倍，不是固定 2.77 倍。

**边界.** 主要实验是 PPO、单步数学和代码，不是 deferred scoring 或 ADR-0008 的双段 GRPO。作者将多轮与 agent 场景留作后续工作。原文没有测量 proximal logprob 重算的单独成本。behavior-policy 构造依赖不同生成段的状态集合不相交，不能把多版本轨迹当成某个已有 checkpoint 的样本。

**对 Cygnus.** I05 的记录合同需要区分生成版本、打分版本和训练消费版本。behavior logprob 必须来自实际生成轨迹的分布，不能用消费时的当前 policy 代替。若比较 decoupled objective 与 TIS，应同时报告额外 forward、staleness 分层 ESS、clip 比例和 held-out 结果。没有这些证据时，不将 `η≤8` 当作通用安全界。

## 本页结论

P15 支持把 baseline 作为独立变量。P17–P19 说明“去掉 std”“token-level loss”“sequence-level ratio”不是同一改动。P24 提供零方差组的保留方案，但其 reward 符号规则不适用于当前 scoring reward。P20、P21 和 P28 分别处理引擎失配、策略滞后和 decoupled objective，不能只靠一个固定 TIS 阈值概括。项目实验应一次改变一个机制，并保存足以重算这些量的逐段记录。

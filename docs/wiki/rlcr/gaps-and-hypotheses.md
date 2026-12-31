---
type: research
title: 空白登记、可检验假设与对比试验草案
description: 把论文未说明、消融缺失和工程约束冲突之处逐条登记，转成可检验假设、对比试验草案与由数值原型给出的优先级排序。
tags: [gaps, hypotheses, experiment-design, comparison]
---

# 空白登记、可检验假设与对比试验草案

本页把论文的**空白 / 缺陷**转成可执行的改进假设与对比试验草案。优先级由 `scripts/wiki/rlcr/prototype_numbers.py` 的 `GapPriorityProbe` 从提取的论文表格计算（输出见 `docs/wiki/rlcr/data/prototype-results.json` 的 `priority_probe`），是「可观察差距大小」的度量，不是偏好判断。

## A. 空白登记

| 编号 | 类型 | 描述 | 出处 / 证据 | 可检验性 |
| --- | --- | --- | --- | --- |
| G1 | 论文未说明 | 主表只给单点，误差区间只在附录分数据集表给 95% bootstrap half-width；OOD 平均未说明是宏平均还是微平均，且不同数据集准确率差异极大（CSQA ~90% vs SimpleQA ~12%） | 表 1 vs `tab:simpleqa_trivia_results` 等 | 用保存的逐题结果重计算加权/分层平均即可检验 |
| G2 | 消融缺失 | 只比较 Brier 与 log 两种 proper scoring rule；未测试其它有界 proper scoring rule（如 spherical）与判定型/双峰奖励形状 | §3、附录 log vs Brier | 在相同训练配方下多臂对比即可检验 |
| G3 | 论文未说明 | 未报告低置信分桶的准确率与高/低估两个方向的错误率；未检查 Brier 形状是否惩罚「做对但低置信」 | 图置信度直方图仅定性描述；CommonsenseQA/GSM8K 上 RLCR ECE 不占优 | 从保存的 confidence/outcome 计算分桶准确率即可检验 |
| G4 | 理论边界 | Theorem 1 是静态期望结论，证明假设可微与 Savage–Dawid 表示，未考虑参数更新、GRPO 组内中心化、采样方差与任务难度非平稳 | 附录 Proof of Theorem 1，tex L1371–1510 | 可构造反例/数值实验或形式化验证 |
| G5 | 与工程冲突 | 论文 always-on 的 `<analysis>`/`<confidence>` 协议改变输出协议；Cygnus rubric-rlcr 用按需打分段，二者训练路径与 token 成本不同 | ADR-0005、ADR-0001 | 实验上需分离协议差异 |
| G6 | 消融缺失 | SFT+RLCR 的 OOD 准确率崩塌只用一行 prompt 的临时修复，未系统比较 KL 正则、多样 RL 数据、SFT 数据规模 | 附录 Analyzing SFT+RLCR | 可直接做对照臂 |
| G7 | 论文与代码不一致 | warmup ratio 论文 0.1，官方 Hotpot 配置 0.05、Math 配置 0.20（且数学 `lr_scheduler_type: linear`）；epoch 论文写 1，官方 math 配置 0.5 | tex L1614–1617 vs `configs/Qwen-7B/*/RLCR.yaml` | 按配置重跑即可对齐 |
| G8 | 文本笔误 | Long RLCR Prompt 的 LaTeX 文本中格式串为 `</analysis> <analysis>`，与正确顺序不符；官方 `system_prompts.py` 为 `</answer> <analysis>` | tex L1708 与 `system_prompts.py` | 对照代码确认 |
| G9 | 未说明 | 论文只在一个 Hotpot 训练的 RLCR 模型上看 TTS 和自洽性；未测试跨模型、跨数据集的鲁棒性 | §4.4、§4.5 | 扩展模型集合复现 |
| G10 | 工程约束 | Cygnus 评测协议与论文上游协议在 format gate、reask、imputation、confidence 默认值上不同，不能直接对比数值 | `docs/wiki/research/rlcr-upstream-metric-alignment.md` | 同输入复算即可分离协议差异 |

## B. 可检验假设与对比试验草案

### H5（原型 gap=1.0，最高）：仅校准奖励的正确性权重 λ 边界

- **假设**：在正确性权重 `λ` 从 1 降到某个阈值之前，纯校准奖励（如 `λ·c − S(q,c)`）会在准确率崩塌前保持非退化；论文只展示 `λ=1` 的 Full-Seq 崩塌，没有扫描 `λ`。
- **变量**：正确性项权重 `λ ∈ {1, 0.5, 0.25, 0.1, 0}`（或 Brier 项系数），其它固定。
- **对照臂**：基线 RLCR（`λ=1`，Brier 形状）；实验臂：仅校准（`λ=0`）与中间 λ；可选加 Cygnus 双峰臂（见 H2）。
- **指标**：Acc、AUROC、Brier、ECE、组内置信度众数占比、低置信分桶准确率、解析失败率。
- **预注册预期**：`λ=0` 在 toy arm 式低置信环境或 Hotpot 上学到低置信错误答案（准确率塌到 ~0）；`λ≥0.25` 保持非退化；存在阈值 λ*。
- **中止线**：任一臂训练 20 步内组内置信度方差 < 0.01 或 accuracy 掉到 0 且不恢复，即中止该臂并记录。
- **需改动文件**：`cygnus/reward/shape.py`（加入可配置 λ 的形状/参数）、`cygnus/reward/model.py`（`RewardConfig` 新字段）、`configs/verl/rubric-rlcr.yaml` 或独立臂配方；测试 `tests/reward/test_shape.py`。

### H2（gap=0.31）：判定型/双峰奖励能否提升 AUROC 与决策质量

- **假设**：论文只遍历 Brier 形状（proper scoring rule）。Cygnus 双峰奖励的最优置信度落在端点：`q = 1` 最优当且仅当给定信息状态下的真实正确率 `p` 超过判定阈值 `p* = 1.25/2.05 ≈ 0.6098`，否则 `q = 0` 最优（`p*` 是 `p` 的阈值，不是置信度阈值）。这可能提升 AUROC/判定准确率，但 Brier/ECE 会按设计变差（报告量而非目标）。
- **变量**：奖励形状 `paper` vs `bimodal`，过渡宽度 `τ` 扫描（默认 0.2）。
- **对照臂**：A 臂 paper 形状；B 臂 bimodal 形状；两臂同数据、同步数、同 seed（`TwoArmRecipes`/`ArmSymmetryCheck`）。
- **指标**：尽量复用 `GLOSSARY.md` 的**校准指标**定义 + 判定型**置信度双峰**（两簇各自与目标值对齐）；以 AUROC 与分桶准确率为报告量；不把 Brier/ECE 当成 bimodal 目标的改进。
- **预注册预期**：双峰臂 AUROC 可能不降或略升，置信度分布明显双峰；低置信分桶（~0.35 以下）准确率可能受危害区影响（ADR-0007 危害区边界 q≈0.3530）。
- **中止线**：pilot 必须带低置信分桶准确率中止线（ADR-0007）；若双峰臂低置信分桶准确率显著低于 paper 臂或训练 20 步内出现置信度坍缩，停止该 τ。
- **需改动文件**：已存在 `cygnus/reward/shape.py`、`TwoArmRecipes`、`scripts/launch_rubric_rlcr_cygnus.sh`（`REWARD_ARM=b`）；只需运行与记录。

### H1（gap=0.21）：OOD 绝对校准仍差（ECE 0.21）与低置信分桶

- **假设**：RLCR 的 OOD ECE 仍为 0.21，且 Hotpot 训练的 RLCR 在 CommonsenseQA/GSM8K 上 ECE 不如 RLVR；根因是 Brier 形状在正确率高时最优置信度靠近 1，训练信号集中在高置信区；加入低置信样本或调整置信度覆盖可能降低 OOD ECE。
- **变量**：训练奖励是否含低置信区间覆盖（如温度/探索、混合采样），或数据混合（加入高不确定样本）。
- **对照臂**：论文 RLCR 配方；实验臂：在相同数据上增加低置信梯度/探索的配方。
- **指标**：OOD 6 数据集平均 ECE/Brier/AUROC、分数据集分层、低置信分桶准确率、组内置信度分布熵。
- **预注册预期**：OOD ECE 低于 0.21，但分布内 ECE 可能上升；CommonsenseQA 的 ECE 不恶化是必要条件。
- **中止线**：OOD 准确率相对基线下降 > 1 个百分点即中止；低置信分桶准确率 < 随机水平（按数据集）即中止。
- **需改动文件**：`cygnus/reward/rubric.py`（prompt 或 rubric 不直接改；探索策略在 `configs/verl/*.yaml`），`scripts/launch_rubric_rlcr_cygnus.sh`（如需新臂环境变量）。

### H3（gap=0.087）：SFT+RLCR 的 OOD 准确率崩塌修复

- **假设**：OOD 准确率从 50.9 掉到 43.8 主要是 Math RL 的格式偏差（答案标签放随机数字），不是纯灾难性遗忘；系统化修复比一行 prompt 更稳定。
- **变量**：修复方式（prompt 指令、KL 正则系数、训练数据混合）。
- **对照臂**：RLCR 基线；SFT+RLCR（原始）；SFT+RLCR + prompt 一行；SFT+RLCR + KL(β=0.01/0.05)；SFT+RLCR + 数据混合。
- **指标**：OOD 5 数据集 Acc、分布内 Math Acc、ECE/AUROC/Brier、answer 标签中非数学数字比例（可自动检测）。
- **预注册预期**：KL 或数据混合使 OOD Acc 回到 ≥48%，接近 prompt 修复的 49.8%。
- **中止线**：分布内 Math Acc 下降 > 3 个百分点即中止。
- **需改动文件**：`configs/verl/` 新配方（KL 系数、数据路径）、`scripts/launch_*.sh` 启动臂参数；无需改内核。

### H4（gap=0.06）：置信度是否必须来自推理链（analysis）

- **假设**：论文 analysis 消融显示去掉 analysis 后 ECE 从 0.03 升到 0.09，但仍优于 RLVR w/ Analysis 的 0.34；若在 Cygnus 按需打分段中复现同构对照，可以判断“推理链内容”与“校准奖励本身”的贡献比例。
- **变量**：打分段是否要求 analysis（rubric 输出格式）。
- **对照臂**：Rubric（现有四条检查项 + analysis）；无 analysis 的 rubric 变体（直接 `<confidence>`）；RLVR 基线；带 analysis prompt 的 RLVR。
- **指标**：Brier/ECE/AUROC、token 数、组内置信度一致性。
- **预注册预期**：有 analysis 略优于无 analysis，但两者都远优于 RLVR w/ Analysis（奖励效应 > 推理链效应）。
- **中止线**：格式解析失败率 > 5% 即中止该臂。
- **需改动文件**：`cygnus/reward/rubric.py` 或其配置化变体、`configs/verl/rubric_agent_loop.yaml`。

## C. 由原型给出的优先级排序

`prototype_numbers.py` 的 `GapPriorityProbe` 按可量化差距（归一化到 [0,1]）输出：

| 排名 | 假设 | 原型 gap | 说明 |
| ---: | --- | ---: | --- |
| 1 | H5 λ 边界 | 1.00 | Full-Seq 准确率 0 → 距离 1 |
| 2 | H2 判定型/双峰奖励 | 0.31 | 1 − AUROC 0.69 |
| 3 | H1 OOD 绝对校准 | 0.21 | OOD ECE 0.21 |
| 4 | H3 SFT+RLCR OOD 崩塌 | 0.087 | RLVR OOD Acc − SFT+RLCR OOD Acc（归一化） |
| 5 | H4 analysis 消融 | 0.06 | 去 analysis 的 ECE 增量（0.09−0.03） |

**排序的限制**：这些 gap 是单一指标的可观察幅度，不包含实现成本、风险（H5 的崩塌风险高）、与 Cygnus 现有方向的契合度（H2 直接对接 ADR-0007，已有双臂启动设施，成本最低）。**偏好选择**（先做哪个、是否接受双峰臂 Brier 变差、是否新增 Lean 形式化）留给用户决定，不在本页擅自定稿。

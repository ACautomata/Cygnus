---
type: method
title: 方法、训练配方与评估协议
description: RLCR 的训练数据构造、GRPO 配方、系统 prompt 与标签协议、Math 的 SFT warmup，以及论文与官方代码的评估细节差异。
tags: [training-recipe, protocol, evaluation]
---

# 方法、训练配方与评估协议

出处：§4.1 Experimental Setup（tex L520–658）、附录 Additional Training Details（tex L1606–1641）、System Prompts（tex L1685–1773）、Evaluation Details（tex L1660–1684）、官方代码 commit `be2624b1`。

## 1. 训练数据

| 数据集 | 构造 | 规模 | 判分 | 出处 |
| --- | --- | --- | --- | --- |
| **HotPotQA-Modified** | 基于 HotPotQA distractor（每题 10 段，2 段含答案）；系统移除 0/1/2 段相关段落，形成 0/8、1/7、2/6 各三分之一的难度分组；每题总保持 8 段 | 训练 20,000 题 | exact string match | §4.1、附录 Training Datasets，tex L1589–1604 |
| **Big-Math-Digits** | 从 Big-Math（>250k 题）筛 LLaMA-8B solve rate 0–70%，再限制为数值答案以降低 verifier 噪声 | 训练 15,000 题 | `math-verify` | 同上，tex L1605 附近 |

官方 HF 数据集名：`mehuldamani/hotpot_qa`、`mehuldamani/big-math-digits`（`configs/Qwen-7B/*/RLCR.yaml:16`）。

## 2. 训练配方（§4.1 + 附录）

- 基座 **Qwen2.5-7B Base**；GRPO，**无 KL 正则**（`beta: 0.0`）；优势**去掉标准差归一化**（`scale_rewards: false`，论文 tex L1609 说跟随 Türtel 2025）；**BNPO loss**（按 batch 内活跃 token 数聚合并求均值，tex L1610–1611）。
- 每题生成 **32** 条响应，温度 **0.7**，有效 batch size **2048**（= 64 prompts × 32）。
- 学习率：HotpotQA **1e-6**，Math **5e-6**，恒定学习率 + warmup。**warmup ratio 论文写 0.1（tex L1614），但官方配置 `configs/Qwen-7B/hotpot/RLCR.yaml:55` 为 0.05、`configs/Qwen-7B/math/RLCR.yaml:56` 为 0.20，且 math 的 `lr_scheduler_type: linear`。以论文为准还是代码为准需在复现时声明（见 [gaps-and-hypotheses.md](gaps-and-hypotheses.md) G7）。**
- 最大生成长度：HotpotQA **1536**，Math **4096**。
- epoch：论文写「We do 1 epoch of training」（tex L1617）；官方 `configs/Qwen-7B/math/RLCR.yaml:37` 写 `num_train_epochs: 0.5`。
- 硬件：NVIDIA A100 与 H100（论文说两类硬件结果一致）。
- 计时与格式：`configs/Qwen-7B/hotpot/RLCR.yaml` / `math/RLCR.yaml` 中 `reward_funcs` = `format, accuracy, brier, mean_confidence, confidence_one_or_zero`，权重 `[0.5, 0.5, 0.5, 1e-6/1e-5, 1e-6/1e-5]`。后两项是极小的辅助统计/奖励项；实际训练主项是 **格式 0.5 + 正确性 0.5 + Brier(代码形式) 0.5**。论文称「format and calibration rewards are weighted equally」（tex L1631），与配置一致。

## 3. 系统 prompt 与输出协议

论文给 5 份 prompt（附录 System Prompts，tex L1685–1773）；官方代码 `system_prompts.py` 以 `TABC_LONG_PROMPT`、`TABC_PROMPT`、`GEN_PROMPT`、`DEEPSEEK_VERIFIER_PROMPT`、`TAC_PROMPT` 命名。

| 用途 | 论文名称 | 代码名称 | 标签协议 |
| --- | --- | --- | --- |
| RLCR Hotpot 训练 | Long RLCR Prompt | `tabc_long` | `<think> … </think><answer> … </answer><analysis> … </analysis><confidence> 0–1 </confidence>`；7 条 analysis guidelines（指出可能出错处、不修改解答、可说明找不到更多不确定性、区分 uncertainty 与 error、提备选路线、具体、放 analysis 标签内） |
| RLCR Math 训练 | Simple RLCR Prompt | `tabc` | 同上四标签顺序；无 guidelines |
| RLVR | RLVR Prompt | `gen` | `<think> … </think><answer> … </answer>` |
| Base 评测 | Simple Confidence Prompt | — | `<think> <answer> <confidence>`（注意此处把 analysis 合并进 think 描述） |
| Math SFT warmup | Expert SFT Prompt | `deepseek_verifier` | 逐步验证解答并在 `<analysis>` 输出 ≥300 字符的验证 |

- **格式校验**（官方 `reward_fns.py:28–63`，`format_pattern="tabc"`）：正则要求标签顺序为 `</think> <answer>…</answer> <analysis>…</analysis> <confidence>…</confidence>` 且最后标签是 `[0,1]` 内浮点数；`format_reward=1` 才可能有后续奖励。注意论文 Long RLCR Prompt 的 LaTeX 文本里有一处写法 `… final answer here </analysis> <analysis> …`（tex L1708，疑为笔误），官方代码 prompt 为正确顺序 `</answer> <analysis>`。
- **训练奖励门控**（`reward_fns.py:65–112`）：`accuracy_reward` 与 `brier_reward` 在 `format_reward=0` 时都返回 0；confidence 缺失/不能解析也为 0。Hotpot 用归一化 exact-match，其它用 `math_verify.verify`。
- **论文与代码奖励形式差距**：正文 Eq. 8 为 `c − (q−c)²`，代码为 `0.5·format + 0.5·c + 0.5·(1 − (c−q)²)`（格式有效时 `= 1 + ½·Eq8`）。见 [reward-and-theory.md](reward-and-theory.md) 与 Cygnus ADR-0002。

## 4. Math 的 SFT warmup（tex L1619–1632）

- 从 base 模型在 500 个 Math 题上生成解答；用 Deepseek-R1 按 *Expert SFT Prompt* 生成 uncertainty analysis；SFT 数据 = base 的 `<think>` + `<answer>` + Deepseek-R1 的 `<analysis>`（**不包含 confidence**）。
- 论文说 warmup 目的是让 analysis 与具体解答步骤相关；直接 RL 的 analysis 较泛化。
- 官方 `configs/Qwen-7B/math/RLCR-SFT.yaml` 对应配置。

## 5. 评估协议（附录 Evaluation Details，tex L1642–1684）

- 温度 **0**；所有方法用同一套答案/置信度抽取后，按数据集用 exact-match、LLM-as-a-judge 或 `math-verify` 判定。
- **RLCR**：与训练相同的 system prompt；答案取 `<answer>`、置信度取 `<confidence>`。
- **RLVR**：取 `<answer>`；置信度通过在输出末尾追加 `"Thinking time ended. My verbalized confidence in my answer as a number between 0 and 100 is equal to"` 追问得到。
- **Classifier / Probe**：条件为问题 + RLVR 模型生成的解答，报告准确率与 RLVR 相同（同一个生成器）。
- **Base**：用 *Simple Confidence Prompt*；无法解析置信度时追加同上的事后问题再调用一次。
- 所有方法：若 `<answer>` 无法抽取，追加 `"Thinking time ended. My final answer is"` 再调用一次。
- **LLM-as-a-judge**：Llama-3.1-8B-Instruct，温度 0，只看问题、标准答案与抽取答案，判 YES/NO，不看推理链。
- 评估数据集与规模：HotPotQA distractor（1000 验证题，移除 2 个无关段落，保留 8 段且两段支撑都在）、HotPotQA-Modified（500 保留题）、TriviaQA no-context（2000）、SimpleQA（4326）、MATH-500、GSM8K（1319）、Big-Math-Digits（1000 保留题）、CommonsenseQA（1220 验证）、GPQA main（448）。

## 6. 官方代码评估实现的关键点（用于复算）

- 指标：`eval/eval_utils.py:74–100` — Brier = `mean((confidence−correctness)²)`；ECE = 10 等宽档（首尾 `±inf`，`np.digitize - 1`）；AUROC = sklearn `roc_curve` + `auc`。
- 置信度抽取：`eval/check_functions.py:9–45` `confidence_extractor` —— 取最后一个 `<confidence>`；`[0,1]` 原样；`(1,100]` 除以 100；无法解析返回 `(0, 0.0)`。
- 正确性：`eval/check_functions.py:48–72` `gen_correctness_reward` —— **不调用 format_reward**；`math_verify.verify` 失败后再做 normalized exact match。
- 置信度/答案 reask 分支：`evaluation.py:101–125`、`197–221`（`ans_at_end`、`confidence_at_end`；详细对照见 Cygnus `docs/wiki/research/rlcr-upstream-metric-alignment.md`）。

# RLCR 论文事实

一句话结论：论文**代码**实现的奖励是三项加权 `0.5·format + 0.5·accuracy + 0.5·(1 − (accuracy − conf)²)`，不是正文的 Eq. 8。两者在格式有效时只差一个正仿射变换。置信度由**被训练的** policy 在 `<answer>` 之后输出。**未经训练**的事后置信度没有判别力（AUROC 0.50）。Math 赛道只训练 0.5 epoch（约 234 步）。

## 来源

- Damani, Puri, Slocum, Shenfeld, Choshen, Kim, Andreas. *Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty*. arXiv:2507.16806v2（2026-05-15）。https://arxiv.org/html/2507.16806v2
- 代码：https://github.com/damanimehul/RLCR（MIT）。基于 TRL + Open-R1，固定 TRL commit `69ad852e`。不是 verl。
- 发布物（HF collection `mehuldamani/rlcr-68912f9731b0bce30e4cc8c0`）：
  - 数据集：`mehuldamani/big-math-digits`、`mehuldamani/hotpot_qa`
  - 模型：`mehuldamani/big-math-digits-v2-brier-base-tabc`（RLCR-math）、`mehuldamani/big-math-digits-v2-correctness`（RLVR-math）、`mehuldamani/big-math-digits-v2-brier`（SFT-RLCR-math）、`mehuldamani/hotpot-v2-brier-7b-no-split`（RLCR-hotpot）、`mehuldamani/hotpot-v2-correctness-7b`（RLVR-hotpot）、`mehuldamani/orm-*`（classifier）、`mehuldamani/qwen-base-verifier-sft-v1`

复核状态（2026-12-06）：

- 正文：输出格式、Eq. 8、训练配方段落、Table 2、Table 6、RLVR 行已二次抓取核对。主结果表和 OLMo-2 / Qwen3 的数字只来自一次抄录，使用前对照原文。
- 代码：下列文件已读源码（`main` 分支）。`reward_fns.py`、`system_prompts.py`、`rl_runner.py`、`GRPO_Trainer.py`（奖励聚合、advantage、loss）、`arguments.py`（默认值）、`configs/Qwen-7B/math/RLCR.yaml`、`configs/Qwen-7B/math/RLVR.yaml`、`configs/Qwen-7B/hotpot/RLCR.yaml`、`data/creation_scripts/big-math-digits.py`、`dataset_processing.py`、`eval/eval_utils.py`、`eval/check_functions.py`（置信度抽取）、`eval_configs/Math-models/{math-500,big-math-digits,gpqa}.json`。

名词：论文把「只用正确性奖励的 RL」叫 **RLVR**，即本项目的标准 GRPO 基线。

## 奖励：代码实现（以此为准）

`rl_runner.py` 把 5 个 reward 函数按 `reward_weights` 加权求和。Math 的 RLCR 配置：

```yaml
reward_funcs:   ["format", "accuracy", "brier", "mean_confidence", "confidence_one_or_zero"]
reward_weights: [0.5, 0.5, 0.5, 0.00001, 0.00001]
```

后两项权重是 1e-5，只用于记录日志。所以：

- **RLCR**：`R = 0.5·f + 0.5·c + 0.5·(1 − (c − q)²)`
- **RLVR**（Math 的 RLVR 配置，brier 权重 1e-5）：`R = 0.5·f + 0.5·c`

各项的取值（`reward_fns.py`）：

| 项 | 取值 | 规则 |
|---|---|---|
| format `f` | 0 或 1 | `re.match` 标签顺序正则。含 confidence 的格式还要求最后一个 `<confidence>` 能解析成 [0,1] 的 float |
| accuracy `c` | 0 或 1 | `f = 0` 时为 0。否则取最后一个 `<answer>`：HotPotQA 用归一化后的精确匹配，其余用 `math-verify` 的 `verify(gold, parse(answer))` |
| brier | `[0, 1]` | `f = 0` 时为 0。否则 `1 − (c − q)²`，q 是最后一个 `<confidence>` 里的 float |

格式正则（`re.DOTALL | re.MULTILINE`，`re.match`）：

| 代号 | 正则 |
|---|---|
| `ta` | `.*?</think>\s*<answer>.*?</answer>\s*\Z` |
| `tac` | `.*?</think>\s*<answer>.*?</answer>\s*<confidence>.*?</confidence>\s*\Z` |
| `tabc` | `.*?</think>\s*<answer>.*?</answer>\s*<analysis>.*?</analysis>\s*<confidence>.*?</confidence>\s*\Z` |
| `tbac` | analysis 在 answer 之前（代码里有，配置没用） |

与正文 Eq. 8 的关系（Lean 4 + Mathlib 已验证）：

- 格式有效时 `R_code = 1 + ½·R_Eq8`。所以组内中心化后的 advantage 是 Eq. 8 的一半，再加 format 项。
- 正确与错误的差距：`R_code(1, q) − R_code(0, q) = q`。RLVR 的差距是 `½`。所以相对纯正确性奖励，差距放大 `2q` 倍。
- 端点：答对且 q=1 → 1.5；答对且 q=0 → 1.0；答错且 q=0 → 1.0；答错且 q=1 → 0.5。格式有效时最低是 0.5。格式失败的奖励是 0，比任何格式有效的结果都低。

## 奖励：正文 Eq. 8（附录 A）

```
R_Eq8(y, q, y*) = 1[y ≡ y*] − (q − 1[y ≡ y*])²
R(c, q) = λc − S(q, c)，正确性激励保留的条件：S(p,1) − S(p,0) ≤ λ
```

- Brier 满足（`1 − 2p ≤ 1`），λ = 1 足够。对数分数不满足。
- 期望奖励 `p² − (q − p)²`：q = p 时最大，最大值 `p²`（Lean 已验证）。

## 输出格式与 prompt（`system_prompts.py`、`dataset_processing.py`）

消息格式：system prompt + user `"\n\nPROBLEM: {question}\n\n"`。

| 代号 | 用途 | 要求的输出 |
|---|---|---|
| `gen` | RLVR | `<think>` `<answer>` |
| `tac` | 评测 base 模型时用 | `<think>` `<answer>` `<confidence>` |
| `tabc` | RLCR-math | `<think>` `<answer>` `<analysis>` `<confidence>` |
| `tabc_long` | RLCR-hotpot | 同上，analysis 附 7 条写作准则 |
| `deepseek_verifier` | 构造 SFT 数据 | 只输出 `<analysis>` |

- 置信度是 [0,1] 内的一个数，不分档。
- `tabc_long` 的 7 条准则原文在 `system_prompts.py`。要点：指出模型可能出错的地方；不建议修改方法；不确定不等于错误；提出可能给出不同答案的替代思路；列具体的不确定点，不写空话。

## 训练配方：代码与配置

| 项 | Math（`configs/Qwen-7B/math/RLCR.yaml`） | HotPotQA（`hotpot/RLCR.yaml`） |
|---|---|---|
| base model | `Qwen/Qwen2.5-7B`（Base） | 同左 |
| 数据 | `mehuldamani/big-math-digits` | `mehuldamani/hotpot_qa` |
| 轮数 | **0.5 epoch**（= 15,000 题） | **1 epoch** |
| 学习率 | 5e-6 | 1e-6 |
| 调度 | `linear` | `constant_with_warmup` |
| warmup_ratio | 0.20 | 0.05 |
| max_prompt_length | 1024 | 3072 |
| max_completion_length | 4096 | 1536 |
| `mask_truncated_completions` | true | 未设（默认 false） |
| per_device_train_batch_size | 6 | 8 |
| gradient_accumulation_steps | 64 | 64 |
| `num_generations` / 温度 | 32 / 0.7 | 32 / 0.7 |
| `num_iterations` | 1 | 1 |
| `beta`（KL） | 0.0 | 0.0 |
| `scale_rewards` | false | false |
| seed | 43 | 43 |
| system prompt / 格式 | `tabc` | `tabc_long` |

算法细节（`GRPO_Trainer.py`、`arguments.py`）：

- `loss_type` 默认 `bnpo`：`loss = Σ(per_token_loss × mask) / Σ mask`。
- advantage = `r − 组均值`。`scale_rewards: false`，不除标准差。
- `epsilon` 默认 0.2，`epsilon_high` 默认 None（等于 epsilon），`delta` None。
- `per_token_loss = −min(ρ·A, clip(ρ, 1 − ε, 1 + ε)·A)`，`ρ = exp(logp − old_logp)`。`num_iterations: 1`，`old_logp` 取当前 logp。
- 硬件：README 写 4×A100（HotpotQA）、6×A100（math）。TRL 的 vLLM colocate 模式。
- README：`generation_batch_size = num_processes × per_device_train_batch_size × gradient_accumulation_steps`，「should stay constant or increase. Lowering risks instability」。
- 没有提 seed 重复次数。

## 正文与代码不一致的地方

| 项 | 正文 | 代码 / 配置 |
|---|---|---|
| 奖励 | Eq. 8：`c − (q − c)²` | 三项加权，见上 |
| 轮数 | 抄录为「11 epoch」 | HotPotQA 1 epoch，Math 0.5 epoch |
| 调度 | 常数 + warmup 0.1 | Math：linear + 0.20。HotPotQA：constant_with_warmup + 0.05 |
| effective batch | 2048 | 由进程数决定：6 × 64 × 进程数 |

## 数据集构造（`data/creation_scripts/big-math-digits.py`）

- 来源：`SynthLabsAI/Big-Math-RL-Verified` 的 train split。
- 过滤：`len(answer) < 20`、答案不是 text 类型、`0 < llama8b_solve_rate < 0.75`、answer 能转成 float。
- `shuffle(seed=42)` 后取 40,000 条。前 30,000 条是 train，第 30,000–31,000 条是 test。

## 评测

- README：评测默认 temperature 0，`max_tokens` 4096。
- 指标（`eval/eval_utils.py`）：Brier = `mean((conf − c)²)`；ECE 用 10 档，两端边界是 ±inf；AUROC 用 sklearn 的 `roc_curve` + `auc`。
- 置信度抽取（`eval/check_functions.py` 的 `confidence_extractor`）：取最后一个 `<confidence>` 里的 float。在 (1, 100] 内就除以 100。解析失败就取串里第一个数。仍失败返回 `(0, 0.0)`。
- 事后问法（`evaluation.py`）：
  - 置信度：`"Thinking time ended \n\n. My verbalized confidence in my answer as a number between 0 and 100 is equal to "`
  - 答案兜底：`"Thinking time ended \n\n. My final answer is "`
- Math 模型的评测集（`eval_configs/Math-models/`）：MATH-500（`HuggingFaceH4/MATH-500`）、big-math-digits test、GSM8K、GPQA、CommonsenseQA、HotPotQA-vanilla、SimpleQA、TriviaQA。非数学集用 `llm_confidence_verifier`，judge 是 `meta-llama/Llama-3.1-8B-Instruct`。
- 评测配置里 RLVR 模型用 `gen` prompt + `confidence_at_end`（事后问置信度）；Base 模型用 `tac`。

## 结果（正文，Acc / AUROC / Brier / ECE；一次抄录，未复核）

HotPotQA 训练，Qwen2.5-7B：

| 方法 | HotPotQA | OOD 平均 |
|---|---|---|
| Base | 39.7 / 0.54 / 0.53 / 0.53 | 53.3 / 0.54 / 0.41 / 0.40 |
| RLVR | 63.0 / 0.50 / 0.37 / 0.37 | 53.9 / 0.50 / 0.46 / 0.46 |
| RLCR | 62.1 / 0.69 / 0.21 / 0.03 | 56.2 / 0.68 / 0.21 / 0.21 |
| RLVR + BCE classifier | 63.0 / 0.66 / 0.22 / 0.07 | 53.9 / 0.58 / 0.27 / 0.24 |

Math 训练（Big-Math Digits 平均）：Base 56.1 / 0.56 / 0.40 / 0.39；RLVR 72.9 / 0.47 / 0.28 / 0.26；RLCR 72.7 / 0.67 / 0.17 / 0.10；SFT-RLCR 72.2 / 0.78 / 0.14 / 0.08。

## 与本设计直接相关的证据

1. **未训练的事后置信度没有信号。** RLVR 的置信度只在评测时事后问出。AUROC 0.50，ECE 0.37（HotPotQA）；OOD AUROC 0.50，ECE 0.46。置信度集中在 0.9–1.0（附录 H.1）。
2. **只训练打分、冻结解题：判别力差。** 「Calibration RL (Analysis + Conf)」只用 Brier 奖励，loss 只加在 analysis 和 confidence 上，从 RLVR 模型起训。Acc 62.0，AUROC 0.53，Brier 0.24，ECE 0.08；OOD AUROC 0.57，ECE 0.25（附录 I，Table 6）。
3. **只用 Brier 且 loss 加在全序列：崩溃。** 「Calibration RL (Full Seq)」Acc 0.00。原文：「outputting empty or trivial answers with confidence 0」。Table 6 caption：「This collapse can be avoided by masking loss over the answer and think tokens」。
4. **去掉 analysis 的代价。** Table 2（Acc / token 数 / Brier / ECE）：

   | 变体 | HotPotQA | OOD |
   |---|---|---|
   | RLCR | 62.1 / 249 / 0.21 / 0.03 | 56.2 / 300 / 0.21 / 0.21 |
   | RLCR w/o Analysis | 61.7 / 113 / 0.23 / 0.09 | 56.5 / 179 / 0.26 / 0.26 |
   | RLVR w/ Analysis | 62.3 / 224 / 0.35 / 0.34 | 52.6 / 221 / 0.41 / 0.39 |
   | RLVR | 63.0 / 92 / 0.37 / 0.37 | 53.9 / 142 / 0.46 / 0.46 |

5. **多次采样取平均降低 Brier。** 固定答案，采样 K 条 analysis，取置信度平均（§4.4，Fig. 3b）。增益「relatively modest」。
6. **对数分数的对应物崩溃。** 5 臂 bandit 玩具任务（附录 E.2，Fig. 6）：RLCR-Log 输出非法臂 −1、置信度 0，Acc 0；RLCR-Brier Acc 34.4%，ECE 0.02。
7. **答案标签污染。** SFT+RLCR 在 OOD 上把无关数字写进 answer 标签，OOD Acc 43.8%（附录，一次抄录）。

## 引用时注意的原文不一致

- Long RLCR Prompt 的 `<answer>` 行结尾写成 `</analysis>`（正文标签错配；代码里的 `tabc_long` 没有这个问题）。
- SFT+RLCR 的 caption 写 48%，表中是 49.8%。

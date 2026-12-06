# T7 评测结果对照表（模板）

Ticket：ACautomata/Cygnus#9。目的：用本框架的评测代码跑论文发布的 RLCR-math 和 RLVR-math checkpoint，校验指标实现，并与论文数字并列。

论文数字来源：arXiv:2507.16806v2 HTML。MATH-500 与 Big-Math Digits 的逐数据集数字取自附录 Table 14、Table 15；平均值取自正文 Table 1(b)（8 个数学集的平均，不是本表两列的平均）。表中的论文数字是论文对 Qwen2.5-7B 数学训练模型的报告值，含 95% bootstrap 半宽；本表不重复置信区间。

## 状态

- 本地实现与离线测试：已完成。
- 服务器实际运行：**未执行**。等 T3 基座升级完成、确认服务器空闲后再跑。
- 运行后填写「本框架」列，并在「差异与排查」记录偏差。

## 协议

| 项 | 值 |
|---|---|
| 解码 | greedy，temperature 0，`max_tokens=4096`，每条题目生成 1 条 |
| 事后置信度问题 | greedy，temperature 0，`max_tokens=20` |
| RLCR checkpoint prompt | 论文 `tabc` system prompt（解题段含 `<analysis>` + `<confidence>`） |
| RLVR checkpoint prompt | 论文 `gen` system prompt（只含 `<think>` + `<answer>`），置信度事后问出 |
| 事后问法原文 | `Thinking time ended \n\n. My verbalized confidence in my answer as a number between 0 and 100 is equal to ` |
| 置信度抽取 | 内核 `ConfidenceParser`：最后一个 `<confidence>`；`(1,100]` 除以 100；`[0,1]` 原样；无法解析时按论文记 0.0 |
| 指标 | 内核 `Calibrator`：AUROC、Brier score、ECE（10 档，两端 ±inf） |
| 正确性 | math-verify，复用内核 `AnswerExtractor` + `OutcomeJudge` |
| 数据集 | MATH-500 `HuggingFaceH4/MATH-500` test；Big-Math Digits `mehuldamani/big-math-digits` test（1000 题） |
| RLCR-math | `mehuldamani/big-math-digits-v2-brier-base-tabc` |
| RLVR-math | `mehuldamani/big-math-digits-v2-correctness` |

## 服务器运行命令

以下命令假设仓库部署在 `/openbayes/home/cygnus/src`，且 T3 已完成依赖升级、服务器空闲。一次服务一个 checkpoint；不要同时占两张卡。

```bash
cd /openbayes/home/cygnus/src
uv sync

# 1) RLCR-math
vllm serve mehuldamani/big-math-digits-v2-brier-base-tabc \
  --served-model-name rlcr-math \
  --port 8000 \
  --max-model-len 6144 \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching
```

另一个终端等待服务就绪：

```bash
curl -sf http://127.0.0.1:8000/v1/models
```

先做冒烟（20 题，只跑 MATH-500）：

```bash
uv run python scripts/eval_math.py \
  --model RLCR-math \
  --served-model rlcr-math \
  --datasets MATH-500 \
  --limit 20 \
  --output runs/t7-eval/smoke-RLCR-math
```

冒烟通过后跑完整评测：

```bash
uv run python scripts/eval_math.py \
  --model RLCR-math \
  --served-model rlcr-math \
  --base-url http://127.0.0.1:8000/v1 \
  --output runs/t7-eval/RLCR-math
```

停止服务后换 RLVR checkpoint，重复同样流程：

```bash
vllm serve mehuldamani/big-math-digits-v2-correctness \
  --served-model-name rlvr-math \
  --port 8000 \
  --max-model-len 6144 \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching

uv run python scripts/eval_math.py \
  --model RLVR-math \
  --served-model rlvr-math \
  --base-url http://127.0.0.1:8000/v1 \
  --output runs/t7-eval/RLVR-math
```

输出：

- `runs/t7-eval/<model>/summary.json`：元数据（模型、checkpoint、数据集、解码配置、服务地址）和每个模型×数据集一行结果。
- `runs/t7-eval/<model>/generations.jsonl`：每条题目的原始回答、gold、outcome、confidence、解析状态、重问文本。

## 资源估计

- 1 张卡（K100_AI 64 GB 或同档）。Qwen2.5-7B bf16 权重约 15 GB；`--gpu-memory-utilization 0.9` 下 vLLM 约占 55–58 GB，剩余给 KV cache。
- 不用 torch/FSDP，不占训练显存；不要与 T3 的训练或权重同步同时运行。
- MATH-500 500 题、Big-Math Digits 1000 题，每题最多 4096 token。实际耗时取决于 vLLM 吞吐；先跑 `--limit 20` 记录吞吐，再估算完整运行。

## 结果表

运行完成后填写。`n/a` 表示单类别导致 AUROC 无定义或该次运行未提供。

| Model | Dataset | n | 本框架 Acc | 本框架 AUROC | 本框架 Brier | 本框架 ECE | 论文 Acc | 论文 AUROC | 论文 Brier | 论文 ECE | ΔAcc | ΔAUROC | ΔBrier | ΔECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RLCR-math | MATH-500 | 500 | 待填 | 待填 | 待填 | 待填 | 59.8% | 0.67 | 0.23 | 0.12 | | | | |
| RLVR-math | MATH-500 | 500 | 待填 | 待填 | 待填 | 待填 | 59.2% | 0.45 | 0.44 | 0.43 | | | | |
| RLCR-math | Big-Math-Digits | 1000 | 待填 | 待填 | 待填 | 待填 | 68.7% | 0.73 | 0.18 | 0.05 | | | | |
| RLVR-math | Big-Math-Digits | 1000 | 待填 | 待填 | 待填 | 待填 | 68.8% | 0.50 | 0.32 | 0.30 | | | | |

参考：论文 Table 1(b) 的 8 集平均是 RLCR 72.7% / 0.67 / 0.17 / 0.10，RLVR 72.9% / 0.47 / 0.28 / 0.26。本表只覆盖其中两个数据集，不应直接与平均值逐项比较。

## 已知协议差异（对照差异时先查这里）

1. **未实现论文的 `ans_at_end` 兜底。** 论文在回答没有 `<answer>` 标签时，会用 `Thinking time ended \n\n. My final answer is ` 再问一次答案。本实现把缺失答案直接判错。若差异集中在 Acc，先检查 `generations.jsonl` 里 missing-answer 的比例，再决定是否补这个兜底。
2. **正确性只用 math-verify。** 论文在 math-verify 判定失败后还会尝试归一化精确匹配。本实现按 ticket 要求只用 math-verify。数值题通常无影响。
3. **没有 bootstrap 置信区间。** 论文附录数字带 95% bootstrap 半宽；本表只报点估计。
4. **事后置信度按 chat 续写实现。** 生产客户端用 vLLM 的 `continue_final_message=true`，把论文问法原文接在 assistant 回答之后，等价于论文把问法接在原始 prompt 文本之后。
5. **解析规则完全按论文。** 缺 `<confidence>` 标签才重问；标签存在但不可解析时记 0.0，不重问；重问仍不可解析记 0.0。

## 排查记录

| 日期 | 运行 | 现象 | 结论 / 下一步 |
|---|---|---|---|
| | | | |

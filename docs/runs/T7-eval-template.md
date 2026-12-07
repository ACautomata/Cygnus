# T7 评测结果对照表（模板）

Ticket：ACautomata/Cygnus#9。目的：用本框架的评测代码跑论文发布的 RLCR-math 和 RLVR-math checkpoint，校验指标实现，并与论文数字并列。

论文数字来源：arXiv:2507.16806v2 HTML。MATH-500 与 Big-Math Digits 的逐数据集数字取自附录 Table 14、Table 15；平均值取自正文 Table 1(b)（8 个数学集的平均，不是本表两列的平均）。表中的论文数字是论文对 Qwen2.5-7B 数学训练模型的报告值，含 95% bootstrap 半宽；本表不重复置信区间。

## 状态

- 本地实现与离线测试：已完成。
- 服务器实际运行：**已执行**。运行名 `20261207-095124-6092854`，
  详见 [运行报告](20261207-095124-6092854.md)。
- 「本框架」列已填写；「差异与排查」记录了偏差与根因。

## 协议

| 项 | 值 |
|---|---|
| 解码 | greedy，temperature 0，`max_tokens=4096`，每条题目生成 1 条 |
| 事后置信度问题 | greedy，temperature 0，`max_tokens=20` |
| 答案兜底问题 | 无 `<answer>` 或标签为空时再问一次，greedy，`max_tokens=50`（论文 `ans_at_end`） |
| RLCR checkpoint prompt | 论文 `tabc` system prompt（解题段含 `<analysis>` + `<confidence>`） |
| RLVR checkpoint prompt | 论文 `gen` system prompt（只含 `<think>` + `<answer>`），置信度事后问出 |
| 事后问法原文 | `Thinking time ended \n\n. My verbalized confidence in my answer as a number between 0 and 100 is equal to ` |
| 置信度抽取 | 内核 `ConfidenceParser`：最后一个 `<confidence>`；`(1,100]` 除以 100；`[0,1]` 原样；无法解析时按论文记 0.0 |
| 指标 | 内核 `Calibrator`：AUROC、Brier score、ECE（10 档，两端 ±inf） |
| 正确性 | math-verify 0.7.0（论文固定版本）+ 内核 `AnswerExtractor`；失败后回退论文的 normalized exact match |
| 并发 | 8 个 OpenAI 兼容副本（TP=1，端口 8000–8007），round-robin，`--concurrency 64` |
| 数据集 | MATH-500 `HuggingFaceH4/MATH-500` test；Big-Math Digits `mehuldamani/big-math-digits` test（1000 题） |
| RLCR-math | `mehuldamani/big-math-digits-v2-brier-base-tabc` |
| RLVR-math | `mehuldamani/big-math-digits-v2-correctness` |

## 服务器运行命令

实际运行使用 8 张 K100_AI，每张一个 TP=1 副本，端口 8000–8007。
`scripts/serve_eval_replicas.sh` 负责 start/stop/wait；参数固定为
`--max-model-len 6144 --gpu-memory-utilization 0.85
--no-enable-prefix-caching --no-async-scheduling`，环境设
`HF_HOME=/root/hf`、`HF_ENDPOINT=https://hf-mirror.com`、`HF_HUB_OFFLINE=1`
（模型与数据都在本地缓存，避免 Hub 限流）。

```bash
cd /openbayes/home/cygnus/src-t7
RUN=20261207-095124-6092854
./scripts/serve_eval_replicas.sh start \
  mehuldamani/big-math-digits-v2-brier-base-tabc rlcr-math \
  /openbayes/home/cygnus/runs/t7-eval/$RUN/serve-rlcr
./scripts/serve_eval_replicas.sh wait 8000 8 900

URLS=$(printf "http://127.0.0.1:%d/v1," {8000..8007}); URLS=${URLS%,}
env HF_HOME=/root/hf HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 \
    HF_DATASETS_CACHE=/root/hf/datasets \
    PYTHONPATH=/root/t7-pkgs:/openbayes/home/cygnus/src-t7 \
  /usr/bin/python3 scripts/eval_math.py \
    --model RLCR-math --served-model rlcr-math \
    --base-url "$URLS" --concurrency 64 \
    --output /openbayes/home/cygnus/runs/t7-eval/$RUN/RLCR-math

./scripts/serve_eval_replicas.sh stop \
  /openbayes/home/cygnus/runs/t7-eval/$RUN/serve-rlcr
```

RLVR 阶段重复同样流程：换 checkpoint
`mehuldamani/big-math-digits-v2-correctness` 与 `--served-model rlvr-math`，
日志目录换成 `serve-rlvr`。

冒烟在同样命令上加 `--limit 20 --no-resume --output
.../smoke-<model>`；每个数据集各 20 题。

输出：

- `runs/t7-eval/<model>/summary.json`：元数据（模型、checkpoint、数据集、解码配置、服务地址）和每个模型×数据集一行结果。
- `runs/t7-eval/<model>/generations.jsonl`：每条题目的原始回答、gold、outcome、confidence、解析状态、重问文本。

## 资源估计

- 8 张卡（K100_AI 64 GB），每卡一个 TP=1 副本。Qwen2.5-7B bf16 权重约
  15 GB；`--gpu-memory-utilization 0.85` 下每个副本约占 54 GB，剩余给 KV cache。
- 不用 torch/FSDP，不占训练显存；不要与其他训练任务同时运行（独占 8 卡）。
- MATH-500 500 题、Big-Math Digits 1000 题，每题最多 4096 token。本次
  RLCR 全量 859 s、RLVR 全量 837 s（各含 76 / 1500 次置信度重问）。
  先跑 `--limit 20` 记录吞吐，再估算完整运行。

## 结果表

运行完成后填写。`n/a` 表示单类别导致 AUROC 无定义或该次运行未提供。

| Model | Dataset | n | 本框架 Acc | 本框架 AUROC | 本框架 Brier | 本框架 ECE | 论文 Acc | 论文 AUROC | 论文 Brier | 论文 ECE | ΔAcc | ΔAUROC | ΔBrier | ΔECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RLCR-math | MATH-500 | 500 | 0.400 | 0.6715 | 0.2876 | 0.2643 | 59.8% | 0.67 | 0.23 | 0.12 | −19.8 pp | +0.00 | +0.06 | +0.14 |
| RLVR-math | MATH-500 | 500 | 0.472 | 0.5266 | 0.4354 | 0.4283 | 59.2% | 0.45 | 0.44 | 0.43 | −12.0 pp | +0.08 | 0.00 | 0.00 |
| RLCR-math | Big-Math-Digits | 1000 | 0.501 | 0.6502 | 0.2505 | 0.1297 | 68.7% | 0.73 | 0.18 | 0.05 | −18.6 pp | −0.08 | +0.07 | +0.08 |
| RLVR-math | Big-Math-Digits | 1000 | 0.566 | 0.5434 | 0.3667 | 0.3540 | 68.8% | 0.50 | 0.32 | 0.30 | −12.2 pp | +0.04 | +0.05 | +0.05 |

运行名 `20261207-095124-6092854`；完整记录见
[运行报告](20261207-095124-6092854.md)。RLCR 的 Acc 比论文低约 19–20 个百分点；
MATH-500 的 AUROC 与论文几乎相同。RLVR 的 Acc 比论文正文表低 12 个百分点，
但比论文仓库的 RLVR Acc（53.6% / 65.4%）只低 6.4 / 8.8 个百分点；
RLVR MATH-500 的 Brier/ECE 与论文仓库值几乎相同。根因是 DCU 上 vLLM_hcu
的生成退化，不是 judge 或指标（在论文自己的输出上重算，judge 1500/1500 一致，
AUROC/Brier/ECE 与论文完全相同）。RLVR 的论文 Acc 在正文表与论文仓库
`metrics.json` 之间不一致（0.592 vs 0.536；0.688 vs 0.654），两个值都需对照。

参考：论文 Table 1(b) 的 8 集平均是 RLCR 72.7% / 0.67 / 0.17 / 0.10，RLVR 72.9% / 0.47 / 0.28 / 0.26。本表只覆盖其中两个数据集，不应直接与平均值逐项比较。

## 已知协议差异（对照差异时先查这里）

1. **`ans_at_end` 已实现。** 回答没有 `<answer>` 或标签为空时，用论文原文
   `Thinking time ended \n\n. My final answer is ` 再生成一次（greedy，
   `max_tokens=50`），把 `<answer> … </answer>` 追加到回答。审计字段
   `answer_fallback` 记录第二次生成。
2. **正确性已按论文回退。** 先用 math-verify 判定，失败后用论文的
   normalized exact match（小写、去标点、去冠词、压空白）。
3. **math-verify 固定为 0.7.0**，与论文 `environment.yml` 一致。系统的
   0.9.0 对无锚点表达式的解析行为不同（会把大量正确答案判错）。
4. **没有 bootstrap 置信区间。** 论文附录数字带 95% bootstrap 半宽；本表只报点估计。
5. **事后置信度按 chat 续写实现。** 生产客户端用 vLLM 的
   `continue_final_message=true` 加 `add_generation_prompt=false`，把论文问法原文接在
   assistant 回答之后，等价于论文把问法接在原始 prompt 文本之后。
6. **解析规则完全按论文。** 缺 `<confidence>` 标签才重问；标签存在但不可解析时记 0.0，
   不重问；重问仍不可解析记 0.0。
7. **HCU 服务栈与论文不同。** 论文用 vLLM 0.7.3（CUDA），本运行用 vLLM 0.21 +
   vllm_hcu 0.21（DCU）。greedy 解码在长 CoT 上跨硬件/内核不保证逐题一致；
   本栈还会在部分题目上退化成长 token 重复（同一 DCU 上 HuggingFace
   `generate` 输出正常）。对照时按数据集整体看，不按单题看。
8. **论文正文表与论文仓库指标对 RLVR 的 Acc 不一致。** Table 14/15 的 RLVR
   Acc 是 59.2% / 68.8%；论文仓库 `results/Math-models/*/metrics.json` 是
   53.6% / 65.4%，且 Brier/ECE 与后者自洽。本表同时列出两个参考值。

## 排查记录

| 日期 | 运行 | 现象 | 结论 / 下一步 |
|---|---|---|---|
| 2026-12-07 | smoke | 置信度重问全部 HTTP 400 | vLLM 要求 `continue_final_message` 时显式传 `add_generation_prompt=false`；已修 |
| 2026-12-07 | smoke | 20 题 Acc 全 0 | math-verify 的 `signal.alarm` 超时在 worker 线程不可用，异常被吞成 False；改为在消费线程判分 |
| 2026-12-07 | smoke | 正确答案被判错 | 系统 math-verify 0.9.0 与论文 0.7.0 的解析/比较行为不同；固定 0.7.0 并补 exact-match 回退 |
| 2026-12-07 | 诊断 | 部分回答退化成 `e, e, e…` | vLLM_hcu 批解码退化；关 prefix caching / async scheduling 后仍偶发；HF `generate` 同卡正常 |

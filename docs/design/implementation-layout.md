# 实现布局

本文件固定跨 ticket 的命名与目录。实现细节按各 ticket 与 TDD 决定。

## 区域与依赖

- `cygnus/reward/` 是内核。它随业务原因变化：奖励规则、rubric 打分、解析与填补、校准指标、打分器接口。
- `cygnus/adapters/` 是外层。它随技术原因变化：verl、vLLM、LLM server、数据、评测、指标落盘。
- 依赖方向只从 `adapters` 指向 `reward`。`reward` 不导入 verl、vLLM、torch、datasets。
- `reward/scorer.py` 定义 `Scorer` 协议。`adapters/rollout_scorer.py` 实现它。

## 内核文件

| 文件 | 内容 |
|---|---|
| `reward/model.py` | `RolloutRecord`、`Diagnostic`、`ParseStatus`、`ConfidenceSource`、`RewardConfig` |
| `reward/rubric.py` | 固定 rubric 文本；构造打分请求的补全轮次 |
| `reward/parse.py` | 置信度抽取；论文事后问法；组内填补 |
| `reward/rules.py` | 格式正则、答案抽取、math-verify 判定、Brier 项、奖励合成 |
| `reward/calibration.py` | AUROC、Brier score、ECE（10 档，两端 ±inf） |
| `reward/entry.py` | `RewardEntry.score_batch(records)` 用例；置信度来源策略 |

## 外层文件

| 文件 | 内容 |
|---|---|
| `adapters/prompts.py` | 论文的 `gen`、`tac`、`tabc`、`tabc_long` system prompt；user 模板 |
| `adapters/data.py` | Big-Math Digits 读取；verl 数据对象与 `RolloutRecord` 的转换 |
| `adapters/rollout_scorer.py` | 通过 LLM server 生成打分段，实现 `Scorer` |
| `adapters/verl_reward.py` | verl `RewardManager`；唯一调用 `score_batch` 的地方 |
| `adapters/eval.py` | 评测流程；复用 `reward/calibration.py` |
| `adapters/metrics.py` | JSONL metrics 与运行目录 |
| `adapters/health.py` | 固定 500 题切片的打分器健康记录 |
| `adapters/scripted_scorer.py` | CLI 演示用的脚本化 `Scorer` |

## 命名

- Python 包名、运行名、配置名前缀统一用 `rubric-rlcr`；Python 标识符用 `rubric_rlcr`。
- 三种置信度来源的配置值：`scoring_segment`、`rollout_tag`、`none`。
- 三个算法预设：`grpo`、`dapo`、`gspo`。
- 配置目录：`configs/verl/`。评测配置目录：`configs/eval/`。

## 测试

- `tests/reward/`：接缝 A，只用假打分器，在普通开发机运行。
- `tests/adapters/`：只测纯函数或假实现；不要求 GPU。
- 测试断言外部行为。契约项（rubric 顺序、原文、重问次数）直接断言。

## 服务器布局

仓库根部署到 `/openbayes/home/cygnus/src/`。第三方基座放 `src/third_party/verl-das`（不提交）。数据、权重、运行目录按 `openbayes-server` 技能：`data/`、`checkpoints/<运行名>/`、`runs/<运行名>/`。

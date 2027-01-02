# Cygnus

[![Validate][badge]][workflow]

Cygnus 是研究推理模型置信度的训练框架。模型先解题，再按一组固定的通用检查项（rubric）
给自己的解答打分。模型用**置信度**表示它认为最终答案正确的概率。训练时，置信度参与奖励计算。

[快速开始](#快速开始) · [方法](#方法对照) · [审计](#离线健康审计) · [评测](#数学评测) ·
[训练](#训练) · [贡献](#贡献) · [术语表](GLOSSARY.md) · [Lean 证明](proofs/README.md)

## 快速开始

**本地即可运行，无需 GPU 或模型服务。** 安装 Git、uv 和 Python 3.11 或更高版本后，在仓库根目录执行以下命令。
首次安装依赖可能需要联网，之后可离线运行示例。

```bash
uv sync --locked
uv run python -m cygnus.cli
```

[示例程序](cygnus/cli/demo.py)读取[六条解答](examples/rubric-rlcr-rollouts.jsonl)和
[预写的打分文本](examples/scripted-scorer.json)，逐条打印奖励。用最后两行核对结果。

```text
calibration n=6 AUROC=1.000 Brier=0.174 ECE=0.262
reward_shape=paper tau=0.200
```

这些指标只描述六条固定样例。示例不训练模型，也不生成 checkpoint。
[项目配置](pyproject.toml)列出了运行依赖 `math-verify==0.7.0`、`pyyaml>=6`、`wrapt>=2.5.2` 和按 Git 提交锁定的 Microscopium。
使用同步训练脚本时，将 `PYTHON_BIN` 指向已安装上述依赖的 Python 3.11+ 解释器，训练节点也需安装这些依赖。
普通推理和训练无需安装 Lean，只有证明验证需要 Lean 工具链。

## 方法对照

在本仓库中，**标准 GRPO** 只根据格式和答案正确性计算奖励。**RLCR** 让模型在回答中同时报告置信度，
并在奖励中加入 [Brier 项][reward]。Cygnus 默认沿用论文代码的奖励形状。置信度越接近目标值，Brier 项越高。

示例中的 `r2` 和 `r5` 都符合格式要求，但答案都错了，目标值为 0。
`r2` 的置信度为 0.8，奖励为 0.680。`r5` 的置信度为 0.2，更接近目标值，因此奖励更高（0.980）。

- [`rubric-rlcr`][scoring] 将置信度移到解题段之后的打分段。只有解题段接收策略梯度。
- [`rubric-rlcr-st`][segments] 也训练有效的打分段，打分段的奖励只用 Brier 项。
  解题段与打分段分别按题目成组，各自计算 GRPO advantage，共享模型权重。

推理时，这两种方法都[按需提供置信度][on-demand]，常规解题响应不含置信度。
请求置信度时，模型要额外生成打分段，成本高于 RLCR 在同一响应中报告置信度的做法。

## 离线健康审计

**没有训练日志**也可以运行[审计测试](tests/adapters/test_health_audit.py)。测试会临时生成记录，检查复算结果。

```bash
uv run pytest -q \
  tests/adapters/test_health_audit.py
```

**已有训练记录**时，将 `RUN_DIR` 设为存放以下三份文件的目录。把命令中的 10 换成这批记录对应的训练步数。

- `health_metrics.jsonl` 存放原汇总。
- `health_rollouts.jsonl` 存放逐样本审计记录。
- `health_payloads.jsonl` 存放记录引用的原文。

```bash
uv run cygnus audit health \
  --run-dir "$RUN_DIR" --step 10
```

双峰奖励还需传入 `--reward-shape bimodal` 和原来的 `--reward-tau` 值。
[审计程序](cygnus/cli/audit_health.py)只读取本地记录，无需加载模型。可根据输出中的 `status` 判断复算结果。

- `matched` 表示逐样本复算与原汇总一致。
- `insufficient_evidence` 表示证据不足。只有汇总时，无法还原逐样本分布。

固定健康切片用于跟踪训练，不能替代独立留出测试。

## 服务器数据与模型配置

在服务器上准备[数学评测](#数学评测)与[训练](#训练)所需的外部模型和数据集（不含本仓库自己训练出的
checkpoint）。在仓库根目录运行交互式脚本 [`tools/setup-server.sh`](tools/setup-server.sh)：

```bash
./tools/setup-server.sh
```

脚本逐个阶段确认后执行，可随时 `Ctrl-C` 中断并重跑；已下载或构建好的目录会跳过。
配置写入仓库根目录的 `.cygnus-setup.env`（已列入 `.gitignore`），
可用 `ENV_FILE=/path/to/file ./tools/setup-server.sh` 指定其他位置。
（仓库测试禁止根目录 `Makefile`，因此入口是仓库内的可执行脚本，不经过 `make`。）

- 阶段 1 检查 `uv` 与仓库位置，询问 `CYGNUS_MODELS_DIR`、`CYGNUS_DATA_DIR`
  （默认 `<仓库>/data/models`、`<仓库>/data`）。
- 阶段 2 询问 `HF_ENDPOINT`（默认 `https://huggingface.co`，中国大陆网络可填 `https://hf-mirror.com`）
  与 HuggingFace token。token 用隐藏输入读取，只通过本次进程的环境变量 `HF_TOKEN` 传给子进程，
  不写入 `.cygnus-setup.env` 或任何文件，也不进入命令行参数或日志；留空表示匿名访问。
- 阶段 3–4 下载 `Qwen/Qwen2.5-7B`（训练基座）与 `meta-llama/Llama-3.1-8B-Instruct`（评测 LLM judge）。
  Llama 是 gated 模型，需要先在模型页接受许可并提供有权限的 token。
- 阶段 5–6 构建 `Big-Math-Digits`（`gen` 与 `tabc` 两套）、固定健康切片与 HotPotQA-Modified 训练数据。
- 阶段 7 下载评测数据集，并把 8 个评测路径变量（`CYGNUS_EVAL_MATH_500`、
  `CYGNUS_EVAL_BIG_MATH_DIGITS`、`CYGNUS_EVAL_GSM8K`、`CYGNUS_EVAL_GPQA`、
  `CYGNUS_EVAL_COMMONSENSEQA`、`CYGNUS_EVAL_HOTPOTQA`、`CYGNUS_EVAL_SIMPLEQA`、
  `CYGNUS_EVAL_TRIVIAQA`）与 `CYGNUS_LLAMA_JUDGE_MODEL` 写入 `.cygnus-setup.env`。

`paper-all-external.json` 还需要自行设置 `CYGNUS_EVAL_OUTPUT_ROOT` 和三个 Cygnus checkpoint 变量
（`CYGNUS_RLCR_CHECKPOINT`、`CYGNUS_RLVR_CHECKPOINT`、`CYGNUS_RUBRIC_RLCR_CHECKPOINT`），不在本脚本范围。
使用前把配置载入当前 shell；访问 gated 模型时还需在当前 shell 中自行 `export HF_TOKEN`（脚本不会保存该变量）：

```bash
set -a; source .cygnus-setup.env; set +a
```

### 与训练启动变量的对应

脚本写出的是目录变量和评测路径变量，不改变启动器读取的变量名。按脚本默认目录
（`CYGNUS_MODELS_DIR=<仓库>/data/models`、`CYGNUS_DATA_DIR=<仓库>/data`）对应如下：

| 用途 | 启动器变量 | 脚本产出的默认路径 |
| --- | --- | --- |
| 训练基座 | `MODEL_PATH` | `$CYGNUS_MODELS_DIR/Qwen2.5-7B` |
| Big-Math-Digits（GRPO 等） | `DATA_DIR` | `$CYGNUS_DATA_DIR/big-math-digits` |
| Big-Math-Digits（RLCR） | `DATA_DIR` | `$CYGNUS_DATA_DIR/big-math-digits-tabc` |
| HotPotQA-Modified | `DATA_DIR` | `$CYGNUS_DATA_DIR/hotpotqa` |
| 固定健康切片 | `HEALTH_SLICE_PATH` | `$CYGNUS_DATA_DIR/health-slice/health-slice-500.jsonl` |
| 评测 judge | `CYGNUS_LLAMA_JUDGE_MODEL` | `$CYGNUS_MODELS_DIR/Llama-3.1-8B-Instruct` |

- `uv run poe train-rubric-rlcr`（`cygnus/launcher/rubric.py`）要求显式提供 `MODEL_PATH`、`DATA_DIR`、
  `HEALTH_SLICE_PATH` 和可写的 `CKPT_ROOT`，不提供默认值；`DATA_DIR` 下需有 `train.parquet` 与
  `test.parquet`。
- `uv run poe train-grpo`、`train-rlcr`（`cygnus/launcher/baseline.py`）的默认路径相对
  `PROJECT_ROOT`，而 `PROJECT_ROOT` 默认是仓库的**父目录**，不是仓库根目录
  （`<PROJECT_ROOT>/data/models/Qwen2.5-7B`、`<PROJECT_ROOT>/data/<big-math-digits | big-math-digits-tabc>`）；
  `uv run poe train-hotpotqa`（`cygnus/launcher/hotpotqa.py`）的 `MODEL_PATH`、`DATA_DIR` 也必须显式设置
  （`DATA_DIR` 指向 `$CYGNUS_DATA_DIR/hotpotqa`）。脚本产物在 `<仓库>/data/...` 下，因此训练时把
  `PROJECT_ROOT` 指向仓库根目录，或直接显式设置这些变量：

```bash
set -a; source .cygnus-setup.env; set +a

export MODEL_PATH="$CYGNUS_MODELS_DIR/Qwen2.5-7B"
export DATA_DIR="$CYGNUS_DATA_DIR/big-math-digits-tabc"   # GRPO 用 big-math-digits，HotPotQA 用 hotpotqa
export HEALTH_SLICE_PATH="$CYGNUS_DATA_DIR/health-slice/health-slice-500.jsonl"
export CKPT_ROOT=/path/to/writable/checkpoints              # 脚本不创建 checkpoint 目录

# 只跑 train-grpo / train-rlcr 时也可只设 PROJECT_ROOT，让默认路径与脚本目录一致：
# export PROJECT_ROOT="$(pwd)"
```

## 数学评测

**需要外部模型服务和数据。** 准备[默认配置](configs/eval/math-paper.json)中的 MATH-500 和 Big-Math-Digits
数据集，用 `RLCR-math` 对应的 checkpoint 启动 vLLM 的 OpenAI 兼容服务。
将服务中的模型名设为 `rlcr-math`，将 `POLICY_URL` 设为以 `/v1` 结尾的服务地址。
以下命令用 `--with` 临时添加评测所需的 `datasets` 包。

```bash
uv run --with datasets \
  cygnus eval math \
  --model RLCR-math \
  --served-model rlcr-math \
  --base-url "$POLICY_URL"
```

在配置的 `output_dir` 下，进入 `RLCR-math` 目录查看生成记录 `generations.jsonl` 和汇总 `summary.json`。
其他任务见[评测配置](configs/eval/)。

## 训练

**训练任务需要八卡 DCU 实例。** 远程运行时先通过 SSH 登录。
确认 DTK 环境可用且 PyTorch 能识别全部八张卡，
再准备干净的 verl-das `580141f9`（内置 verl `88512193`）、Ray、vLLM 和本包依赖（含 `wrapt`）。
启动器通过 `VERL_USE_EXTERNAL_MODULES=cygnus.verlplugin` 加载[verl 插件](cygnus/verlplugin.py)，不再给 verl 打源码补丁。
挂载模型、数据集与健康切片，为 checkpoint 准备可写的持久卷目录。

- 比较论文代码的奖励形状与双峰奖励，请按[两臂配方](docs/wiki/two-arm-recipes.md)分别启动。
- 训练打分段时，设置 `SCORING_ARM=rubric-rlcr-st` 以选用[分段训练配置](configs/verl/rubric-rlcr-st.yaml)，
  不要同时设置 `REWARD_ARM`。
- 预发布与训练提交只从干净的 `release/<x.y.z>` 分支发起，提交前运行 `uv run poe check-experiment-release` 并把分支与完整 SHA 记入发布 PR（服务器按该 release 分支或固定 SHA 检出）；实验 issue 在实验证据齐全前用 `Refs <完整 issue URL>` 保持 open。
  本地预览可用 `uv run cygnus train recipe configs/verl/rubric-rlcr.yaml --arm b` 或查看 `uv run poe --help`。

仓库不附带训练产物。checkpoint、样本和数据集保存在持久卷。
实验日志和最终运行记录发布到 [GitHub Releases](https://github.com/ACautomata/Cygnus/releases)。

## 仓库导航

- 查概念与出处，见[术语表](GLOSSARY.md)、[研究 Wiki 总索引](docs/wiki/index.md)、[RLCR 论文解读](docs/wiki/rlcr/index.md)和[相关工作](docs/wiki/related/index.md)。
- 核对实现，见[设计决策](docs/adr/)与[奖励计算](cygnus/reward/)。
- 核对证明，见[分段训练的主张与定理][research]和 [Lean 证明包](proofs/README.md)。
  分段训练的证明只覆盖给定假设下的有限代数，训练效果和分布式实现的正确性仍需另行验证。

## 贡献

先建 GitHub issue，从 `develop` 切出 `feature/issue-<N>-<slug>` 分支，向 `develop` 提交 PR。
分支命名、Conventional Commits、PR 流向与 issue 链接规则由 Sagittarius 插件统一约束，本地无需安装 Git hooks。
向 `develop` 的 PR 在正文可见位置（HTML 注释之外）写明 `Closes #N`；实验票据需保持 open 时改用 `Refs <完整 issue URL>`。

本地验证统一走共享入口 `.github/scripts/validate.py`：

```bash
uv run python .github/scripts/validate.py --scope ticket
uv run python .github/scripts/validate.py --scope full
```

`full` 运行非 proof Python 回归、隔离环境安装示例（`installed-example`）、`shell-syntax`、Lean 证明审计（`proof`）与 `reward-identity`。
CI 的必需 `proof` check 直接对应确定性的 `--check proof` 与 `--check reward-identity` 结果（Lean 工具链与依赖由 `proofs/lean-toolchain` 和 `proofs/lake-manifest.json` 固定并缓存），不依赖外部 AI 审批。
各 scope 映射、proof 缓存与 cold/warm 计时规则见 [AGENTS.md](AGENTS.md)，评审准则见 [REVIEW.md](REVIEW.md)，文档与产物边界见 [document-policy.md](docs/agents/document-policy.md)。

## 引用与许可证

引用 RLCR 方法时请注明原论文
[*Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty*][paper]
（arXiv:2507.16806v2）。Cygnus 采用 [GPL-3.0](LICENSE) 许可证。

[badge]: https://github.com/ACautomata/Cygnus/actions/workflows/validate.yml/badge.svg?event=pull_request
[workflow]: https://github.com/ACautomata/Cygnus/actions/workflows/validate.yml
[paper]: https://arxiv.org/html/2507.16806v2
[scoring]: docs/adr/0001-scoring-segment-is-inference-only.md
[reward]: docs/adr/0002-reward-follows-paper-code.md
[on-demand]: docs/adr/0005-confidence-on-demand.md
[segments]: docs/adr/0008-train-scoring-segments-as-separate-grpo-groups.md
[research]: docs/wiki/research/rubric-rlcr-st-segment-algebra.md

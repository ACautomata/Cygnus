# Cygnus Agent Guide

本文件只记录 Cygnus 独有的研究、实验、验证、Lean 证明与产物边界。

## 研究入口

- 命令与任务用 `uv run cygnus --help` 和 `uv run poe --help` 发现；快速开始、方法对照、健康审计、数学评测与训练说明见 `README.md`。
- 领域词汇以根目录 `GLOSSARY.md` 为准；架构与科研取舍见 `docs/adr/`，研究结论与实验配方统一见研究 wiki `docs/wiki/`（总索引 `docs/wiki/index.md`，含 `docs/wiki/research/` 与 `docs/wiki/two-arm-recipes.md`）。术语使用 `GLOSSARY.md` 的定义，不与既有 ADR 静默冲突。
- Lean 证明包、定理与 TeX 推导位于 `proofs/`（说明见 `proofs/README.md`）；研究 wiki 总索引见 `docs/wiki/index.md`，下设 `docs/wiki/rlcr/index.md`（RLCR 原论文）与 `docs/wiki/related/index.md`（相关工作）。

## 实验预发布约束（semver release + 固定 SHA）

提交训练服务器的实验（含 smoke、pilot、正式训练与续训）必须来自干净的 `release/<x.y.z>` 分支：

1. 在 feature 分支完成开发与验证后合入 `develop`，再从 `develop` 切出三段数字版本号分支 `release/<x.y.z>` 并推送（`cygnus/launcher/checkout.py` 只接受 `release/\d+\.\d+\.\d+`）。禁止从 feature 分支或 `main` 提交实验，旧的 `release/<issue>-<slug>` 形式已退役。
2. 提交服务器前在干净的 release 工作树执行 `uv run poe check-experiment-release`，把输出的分支与完整 commit SHA 记入面向 `main` 的发布 PR；服务器使用同一 release 分支或按该完整 SHA 固定检出（本地先 fetch 对应远端引用）。训练启动器在创建运行目录前复查工作树干净与分支名。代码变化后更新 release 提交并重新验证受影响的实验。
3. 在发布 PR 记录运行 ID、证据与验收结论。实验票据在实验证据齐全前保持 open：PR 正文用 `Refs <完整 issue URL>` 关联，不用 `Closes #N` 提前关闭；纯代码 PR 也不能声称实验完成。

## Validation facade

本地与 CI 的确定性验证统一通过 `.github/scripts/validate.py`（推荐 `uv run python .github/scripts/validate.py --scope <scope>`，或加 `--check <name>` 重复指定单项检查）。检查名固定为 `python-tests`、`shell-syntax`、`installed-example`、`proof`、`reward-identity`：

- `ticket`：按 `--base`（默认 `HEAD`）相对改动的文件映射目标测试并带 `-m "not proof"` 运行：改动的 `tests/**/test_*.py` 自身；`cygnus/<pkg>/...` 映射 `tests/<pkg>/**/test_*.py`；`cygnus/verlplugin.py` 与 `cygnus/verl/` 映射 `tests/adapters/` 下 `test_verl*.py`/`test_segment*.py`/`test_dual_segment*.py`；`proofs/verifiers/` 映射 `tests/audit/**/test_*.py`；`proofs/tools/` 映射 `tests/test_proof*.py`；`.github/scripts/validate.py` 与 `check_support.py` 映射 `tests/test_validate.py`。无目标测试时 `python-tests` 为 `skipped`（附原因）。
- `merge`：上述目标测试加上 `SHARED_CONTRACT_TESTS` 中的共享生产契约测试（arm 启动、记录预检、委派、部署文件与双臂契约）。
- `full`：全量非 proof Python 回归（`-m "not proof"`）加 `installed-example`（在临时隔离环境安装 wheel 并执行 `python -I -m cygnus.cli`）、`shell-syntax`（对 git 跟踪的 `.sh` 和 `#!` bash/sh 入口执行 `bash -n`）、`proof`、`reward-identity`。
- `proof`：`proof` 检查（经 `proofs/tools/prepare_proofs.py` 准备依赖并执行 `lake build`，编译退出码 0 即 `passed`、非 0 即 `failed`）与 `reward-identity`（`cygnus.cli.reward_identity` 以 Microscopium 原生 `CheckRunner` 与严格 `Manifest` 汇总 `@check` 绑定、公理审计与声明的 pytest 证据）。

规则：每个检查独立报告 `passed`、`failed` 或 `skipped`；`skipped` 必须带原因且绝不计为 `passed`。`python-tests` 的 pytest 命令带 `-m "not proof"`；`reward-identity` 一致性测试中跳过、未运行或被 `--deselect` 的节点都不算通过。

## Lean formalization、proof cache 与 runtime trace

- 梯度策略科研强制遵循 `docs/agents/gradient-policy-formalization.md`：定理包只形式化并承诺被 `@check` 绑定的 55 条命题（13 个保留模块），其余方法边界由 Python 测试与文档声明，不再要求为每条潜在可形式化主张新增 Lean 定理；绑定定理须陈述忠实且关系可追溯，禁止 `sorry`、`admit`、`native_decide`、`axiom`，公理依赖限于 `propext`、`Classical.choice`、`Quot.sound`；公理闭包由 `reward-identity` 的 Microscopium `CheckRunner` 逐条裁决，临时 `#print axioms` 探针不入库。Lean 证明不能替代实验，实验也不能替代 Lean 证明；“Lean 已编译”不等于独立 kernel 重放或生产代码已验证。
- 工具链与依赖分别由 `proofs/lean-toolchain` 和 `proofs/lake-manifest.json` 固定。`proofs/tools/prepare_proofs.py` 按两者内容的哈希在共享只读缓存（默认 `~/.cache/cygnus-lean`，可用 `CYGNUS_LEAN_CACHE_DIR` 覆盖）准备依赖并链接到 `proofs/.lake/packages`，Frontier 编译产物留在当前 worktree 的 `proofs/.lake/build` 并以成功标记记录；准备过程从不运行 `lake update`，失败构建绝不写入成功缓存。
- CI `proof` job（`.github/workflows/validate.yml`，job key 与 check name 均为 `proof`）直接表示确定性的 `proof` 与 `reward-identity` 结果：以 PR head SHA 检出（`persist-credentials: false`）、`uv sync`、安装固定 elan toolchain、恢复/保存 `cygnus-lean` 缓存（仅成功时保存），运行 `--check proof` 与 `--check reward-identity`，生成 `reports/reward-identity.json` 与 `.md` 摘要，`if: always()` 上传 `reward-identity` artifact，并把 `cache-hit`、耗时秒数、proof outcome、toolchain 与 manifest sha256 写入 `GITHUB_STEP_SUMMARY`。该 job 无外部依赖 job（无 `needs`），不读取 token、reviews 或外部 artifact，不接 AI 评审或外部 proof 审批。
- **cold/warm 计时**：Lean 构建与缓存比较必须分别记录 cold（冷缓存、无复用依赖）与 warm（热缓存）两次实测耗时和 `cache-hit` 标志；没有成对实测数据不得声称加速。CI 冷/热数据取自 job 的 `Proof build evidence` summary。
- 绑定与编译门禁：装饰器中的 `@check` 是 Python—Lean 关系唯一来源（稳定 relation ID、适用条件、精确 pytest node ID），`cygnus/cli/proof_bindings.py` 用 Microscopium `SpecRegistry` 收集 `cygnus/` 生产包内的 `@check` 绑定（排除 `verl` 与 `verlplugin.py`：其顶层依赖可选训练依赖 `verl`/`transfer_queue`，且不含任何 `@check` 绑定），不维护第二套目标清单或盘点器。`proof` 检查只表示 `lake build` 编译通过（经 `proofs/tools/prepare_proofs.py`）；定理存在性、无 `sorry` 与公理白名单由 `reward-identity` 的 `CheckRunner.verify_all(..., force=True)` 逐条裁决，并要求每条绑定 `PASSED`、每条 relation 都有实际通过的 pytest 证据；缺失绑定、测试跳过或被 `--deselect` 都不算通过。
- 运行时追溯与评审：核心功能完成定义见 `docs/agents/requirement-to-runtime-trace.md`，从生产入口沿调用链追到可观察效果（测试专用调用方不算生产使用），并用对应 commit 的 `reward-identity` artifact 核对 relation 测试证据；评审准则见 `REVIEW.md`。`proofs/README.md` 与 `docs/wiki/research/` 记录各主张的数学边界。

## 研究 wiki 与产物边界

- 研究 wiki：统一库位于 `docs/wiki/`，总索引 `docs/wiki/index.md`；收录研究结论与实验配方（`docs/wiki/research/`、`docs/wiki/two-arm-recipes.md`）、RLCR 原论文（`docs/wiki/rlcr/index.md`）与相关工作（`docs/wiki/related/index.md`）；原 `proofs/` 下的研究文档也已归入 `docs/wiki/research/`。
- 产物与文档边界遵循 `docs/agents/document-policy.md`：协调记录、交接与实现报告留在 GitHub issues/PR；实验日志与最终运行记录发布到 GitHub Releases；checkpoint、样本、数据集放持久卷，绝不提交 Git；生成的 `reports/reward-identity.json`、`.md` 以及 `.lake/` 构建产物、临时公理探针不入库。`docs/agents/` 只保留形式化准则、requirement-to-runtime trace 与文档边界三份 Cygnus 文档，不维护与外部插件或工具重复的通用流程散文。

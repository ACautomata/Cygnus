# Git Flow、审查与任务入口（Sagittarius 指针 + Cygnus 特有规则）

Git Flow 分支模型、分支命名正则与长度（≤72）、Conventional Commits、PR 流向与 issue 链接、worktree 推送映射、短期分支生命周期与本地 PreToolUse 拦截，统一由 **Sagittarius 插件**拥有和实现。本文只给出指针与 Cygnus 特有规则，不复制插件散文。

## 权威来源与主动检查

- 插件规则源：插件自带 `config/gitflow.toml`（唯一 Git 规则源）。**仓库根目录不放置 `gitflow.toml`**；CI runner 读取插件 `CiAssetCatalog` 渲染到 `.github/sagittarius/gitflow.toml` 的同源副本。修改规则必须改插件上游，不能在本仓库覆盖。
- Agent 规则与评审循环命令：加载 `/sagittarius:gitflow` skill（包含 feature/release/hotfix、worktree refspec 映射、`review status/attach/stop/resume` 与本地修复 `prepare`/`verify`/`publish` 协议）。
- 本地主动预检（离线，不依赖本地 git hooks）：
  - `/sagittarius:lint`；或
  - `python3 <plugin-cache>/cli.py gitflow check`（另支持 `branch`、`target`、`message`、`pull-request`、`push` 子命令；退出码 0 通过、1 规则违规、2 环境错误）。
- 本地 Git 强制改由两层执行，仓库不再维护本地 git hooks 或自研 Git linter：本地会话由 Sagittarius 插件 PreToolUse hook 拦截（分支名、保护分支禁直提、Conventional Commits、禁删短期分支、推送 refspec 与提交 Python AST 检查）；CI 由 `.github/workflows/git-flow-lint.yml`（job `git-flow`，调用 `.github/sagittarius/pr_lint.py`）执行。

## 分支与合并速查

| 分支 | 起点 | PR 目标与方式 | 命名 |
| --- | --- | --- | --- |
| `feature/*`（推荐 `feature/issue-<N>-<slug>`） | `develop` | PR 到 `develop`，squash | `feature/<kebab-case>` |
| `release/<x.y.z>`（仅三段数字 semver，不带 `v`） | `develop` | PR 到 `main`，squash；合入后打 `v<x.y.z>` tag | 严格 semver |
| `hotfix/<x.y.z>`（仅三段数字 semver） | `main` | PR 到 `main`，squash；合入后打 `v<x.y.z>` tag | 严格 semver |
| `support/<major>.x` | `main` | 长期维护分支，不并入 `develop`、不自动删除 | `<major>.x` |

Cygnus 补充约束（与插件一致或为本仓特有）：

- PR 正文必须在 **HTML 注释之外的可见文本** 中包含 issue 引用：普通 PR 用 `Closes #N` 或完整 issue URL；`main` → `develop` 同步 PR 与尚未完成验收的实验 PR 用 `Refs <完整 issue URL>`（同步 PR 正文引用 issue URL 满足链接规则且不误关 issue）。
- `main` → `develop` 同步 PR（head 恰为 `main`、base 恰为 `develop`）必须 **merge commit** 合并；feature/release/hotfix PR 用 **squash**（不带 `--delete-branch`）。
- 短期分支只由 `issue-branch-lifecycle.yml`（runner `.github/sagittarius/lifecycle.py`）在所有关联 issue 关闭且无 open PR 后自动删除；误删看门狗按插件规则恢复仍绑定 OPEN issue 的分支。禁止手动删远端短期分支；本地引用可用 `git branch -D` 清理。仓库 `delete_branch_on_merge` 由 `/sagittarius:init` 保持 `false`。
- `main` 与 `develop` 是受保护分支：不直提、不直推、不手动删除。原生隔离 worktree 的本地 `worktree-*` 分支可按插件约定提交，但推远端必须用 `git push origin HEAD:refs/heads/feature/issue-<N>-<slug>`，PR `--head` 指向该合规远端分支。

## Cygnus 实验预发布（仓库特有）

提交训练服务器的实验必须来自 semver `release/<x.y.z>`（包括 smoke、pilot、正式训练和续训）。`release/<issue>-<slug>` 已退役：`cygnus/launcher/checkout.py` 与插件分支正则都只接受三段数字版本号。

1. 在 `feature/*` 完成开发、测试、计划生成和只读预检，通过 PR 合入 `develop`。禁止从 feature 分支直接提交实验。
2. 从 `develop` 切出 `release/<x.y.z>` 并推送，建立面向 `main` 的发布 PR 并关联实验 issue。实验验收前用 `Refs <完整 issue URL>`，不要提前关闭实验票据。
3. 提交服务器前在干净的 release 工作树执行 `uv run poe check-experiment-release`，将输出的分支与完整 SHA 记入发布 PR，只提交该版本。服务器使用同一 release 分支或按该 SHA 固定检出（本地需已 fetch 对应远端引用）。训练启动器会在创建运行目录前复查。
4. 在发布 PR 中记录运行 ID、证据及验收结论。代码变化后更新 release 提交并重新验证受影响的实验。验收后按上表合入 `main`、打 `v<x.y.z>` tag，并开 `main` → `develop` 同步 PR（merge commit，`Refs <issue URL>`）。

## CI 审查与 `@claude` 入口

1. **PR-Agent（Cygnus 保留，`.github/workflows/pr-agent.yml`）**：GLM 主审 + Kimi 兜底，产出结构化 `review` 输出和 `pr-agent-review-gate-<run_id>` 制品，由 job `Validate clean structured review` 发布 gate 日志。`validate.yml` 的必需 `proof` job 与 `cygnus.cli.proof_review` / `proof_approval` 依赖这条链做 proof CI approval。不要把它当普通重复评审删除；改它触发 `gate.pr_agent_workflow`，需人工审批。
2. **Sagittarius AI review（`.github/workflows/claude-review.yml`）**：与 `CiAssetCatalog().target_files()` 逐字节一致。只读审查（`review: true`、`review_mode: observe`、`review_post_inline: true`），订阅 label 为 `claude-review:auto`，默认模型 `claude-fable-5-2`（可用仓库 Actions variable `SAGITTARIUS_REVIEW_MODEL` 覆盖）。固定供应链 action SHA；job 通过 `secrets.ANTHROPIC_API_KEY` 非空门控，维护者在 Settings → Secrets and variables → Actions 配置前自动跳过并成功结束。它不是必需状态检查，合并判断看必需 CI、人工线程和当前 head 的 Review Ledger 收敛状态，而不是只看 workflow 绿色。评审循环管理用插件 `review status|attach|stop|resume`（见 `/sagittarius:gitflow`）；AI reviewer 不会改代码、resolve 人工线程或写 `REVIEW.md`，但 `REVIEW.md` 内容哈希属于评审标准快照，改它会触发 `review-standard-changed`。
3. **`@claude` mention（Cygnus 保留，`.github/workflows/claude-code.yml`）**：处理评论/issue 中的普通 `@claude` 请求（GLM 主 + Kimi 兜底）。为避免与 Sagittarius `issue_comment` 命令 workflow 双触发，它精确排除首行恰为 `@claude review`、`@claude review always` 或 `@claude review stop` 的评论（兼容 LF/CRLF 首行结尾）；其他非命令文本（如 `@claude review this PR`）仍走 mention flow。

Ordo 的两阶段审查编排、autofix 脚本、对应会话 hooks、`make review-*` 任务与 `/review dismiss` 命令协议均已退役删除；旧的 PR-Agent 门控 GLM 深审 workflow 已被上述插件只读审查 workflow 取代。`REVIEW.md` 保留并改写为通用审查准则 + Cygnus 特有准则。PR 线程解决走 GitHub 原生 review 流程。

## 标签、插件与远端自举（仓库特有）

仓库自举脚本保留为 `.github/scripts/bootstrap_repo.py`，**只做 labels 与 plugins**：

- 创建缺失的 triage 标签（读取 `docs/agents/triage-labels.md`）与插件订阅标签 `claude-review:auto`；
- 安装/启用缺失的 `mattpocock-skills`、`pstack` Claude 插件；
- 从不写入 Actions secret，从不改 `core.hooksPath` / `~/.claude/settings.json` autoMode，也不创建 `develop`、修改 `delete_branch_on_merge` 或应用 rulesets。

先 dry-run 预览，确认后再执行：

```bash
python3 .github/scripts/bootstrap_repo.py --dry-run
python3 .github/scripts/bootstrap_repo.py
```

如 `gh auth token` 对标签写入权限不足，可在 gitignored `.env` 中设置仅用于 labels 的 `GH_ADMIN_TOKEN`（脚本不会把它写进 GitHub Secrets）。规则集、`develop` 初始化与 `delete_branch_on_merge=false` 由 `/sagittarius:init` 负责；线上 required checks 与 rulesets 调整由维护者/协调者手动通过 `gh api` 执行，仓库脚本不代改线上保护配置。Cygnus `.claude/settings.json` 只声明 `mattpocock` / `cursor-plugins` 插件市场与启用项，不挂 SessionStart 自举 hook。

## Python AST lint（唯一临时双轨例外）

Sagittarius 0.2.1 尚无与 Cygnus 现状兼容的云端 Python AST runner，且其默认 PY201 不接受现有研究模型的 `str, Enum` 基类。因此暂保留本仓 Python AST linter：

- 实现与配置：`.github/scripts/lint_python.py` 与 `python-rules.toml`（`exclude = []`，`allowed_bases` 显式包含 `"str"`、`"builtins.str"`）。**不得为了迎合插件 PY201 去改研究模型的 `str, Enum` 语义**。
- 入口（全部 Python-only，不含任何 Git policy）：
  - 本地：`python3 .github/scripts/lint_python.py`、`make lint-python`、`make lint-python-staged`；
  - CI：`.github/workflows/python-lint.yml`，job `python-lint`，执行 `python3 .github/scripts/lint_python.py`。
- `Makefile` 只保留 Python lint 任务，不再提供 Git lint、bootstrap、auto-mode、lifecycle 或 review 任务；Python 规则测试为 `tests/test_lint_python.py`，bootstrap 测试为 `tests/test_bootstrap_repo.py`，统一随 `pytest`（`validate.py`）运行。

# Git Flow、任务入口与审查工作流

Cygnus 在自有 `docs/agents/contribution-policy.md` 之上接入 Ordo v0.4.0 的规则文件与任务入口：

- **Ordo 规则源**：`gitflow.toml`（分支命名、基础分支、提交信息、issue 链接与 `sync_prs`）、`python-rules.toml`（Python OOP AST 规则），由 `.githooks/lib/lint_git.py` 与 `.githooks/lib/lint_python.py` 读取。
- **Cygnus 贡献策略**：`docs/agents/contribution-policy.md` 的 JSON 配置块与 `scripts/contribution_policy.py` 仍是 `contribution.yml`（`contribution-policy` 必需检查）的执行依据，负责实验 `release/<issue>-<experiment>`、历史保留分支（grandfathered patterns）与 issue 引用状态校验。
- **任务入口**：根目录 `Makefile`。运行 `make help` 查看全部任务；常用任务：
  - `make hooks`：设置本地 `core.hooksPath = .githooks`（也可用 `bash scripts/install_git_hooks.sh`）。
  - `make lint-git`：检查当前分支命名、基础分支与提交区间信息。
  - `make lint-python` / `make lint-python-staged`：按 `python-rules.toml` 检查仓库或暂存的 Python 文件。
  - `make test`：运行 Ordo 治理模块自测（`.github/tests/`）。Cygnus 业务与仓库测试通过 `scripts/validate.py`（见 `workspace-protocol.md` 与 CI `validate.yml`）执行。
  - `make lint-pull-request`：环境变量 `HEAD_BRANCH`、`BASE_BRANCH`、`PR_BODY` 对应的 PR 规则检查。

## 本地 hooks 桥接

`.githooks/` 下三个 hook 同时兼容两套体系（各自在对应文件存在时执行）：

- `commit-msg`：仓库有 `Makefile` 时调用 `make hook-commit-msg`；存在 `scripts/contribution_policy.py` 时同时执行 Cygnus subject 校验。两者都通过才算通过。
- `pre-commit`：调用 `make hook-pre-commit`，检查当前分支命名与暂存 Python 文件的 OOP 规则。
- `pre-push`：仓库有 `Makefile` 时调用 `make hook-pre-push`（拦截手动删除受保护与短期分支、检查当前分支提交），同时执行 Cygnus 分支命名校验；手动删除短期分支的远端兜底由生命周期工作流负责。

## 分支模型与合并方式

| 分支 | 从哪来 | 合并到 | 合并方式 | 生命周期 |
| --- | --- | --- | --- | --- |
| `main` | — | — | — | 受保护，只接收 `release/*`、`hotfix/*` 的合并以及同步回 `develop` 的 PR |
| `develop` | `main` | — | — | 受保护，只接收 `feature/*`、`release/*`、`hotfix/*` 的合并 |
| `feature/*` | `develop` | `develop` | squash | 短期分支；名称可含 `issue-<number>`（如 `feature/issue-257-ordo-v0-4`）绑定生命周期 issue |
| `release/*` | `develop` | `main` | 依 `contribution-policy.md`（实验证据经 release 合入 `main` 并回合同步到 `develop`） | 短期分支，关联发布/实验 issue |
| `hotfix/*` | `main` | `main` | squash | 短期分支，关联合并回 `main` 并同步 `develop` |

`main` → `develop` 的同步 PR 在 `gitflow.toml` 的 `pull_request.sync_prs` 中登记，跳过 topic 分支与提交区间检查，但仍需 issue 链接。合并 PR 到 `main`/`develop` 时不要加 `--delete-branch`，也不要 `git push --delete` 删除短期分支。

## 短期分支与 issue 生命周期

`.github/workflows/issue-branch-lifecycle.yml` 调用 `make lifecycle-pr`、`lifecycle-issue`、`lifecycle-deleted-ref`、`lifecycle-sweep`（实现位于 `.github/branch_lifecycle.py`）：

- 关联 issue 全部关闭且没有 open PR 后，自动清理对应的短期分支；issue 只关闭不物理删除。
- PR 合并到非默认分支 `develop` 时，GitHub 不会原生识别 closing keyword，`branch_lifecycle.py` 按 `gitflow.toml` 的 `closing_patterns` 解析并关闭关联 issue。
- 分支名中的 `issue-<number>` 通过 `branch_issue_patterns` 关联 issue；关联合并时也会在正文中写 `Closes #N`（或完整 issue URL `https://github.com/ACautomata/Cygnus/issues/N`）以同时满足两套规则。
- 若手动误删远端分支，`delete` 事件看门狗会在关联 issue 仍为 OPEN 时按记录恢复分支。
- 仓库当前 `delete_branch_on_merge` 与 rulesets 由远端设置/管理员管理；未经确认不要通过自举脚本修改。

## AI 审查与 review autofix

### Cygnus 当前 CI 审查

`develop` 上的 CI 审查继续使用仓库既有的两阶段工作流：

1. `.github/workflows/pr-agent.yml`：PR-Agent 快审（GLM / Kimi 模型链）并产出结构化 gate 结果。
2. `.github/workflows/claude-review.yml`：仅在 PR-Agent 结构化结果 clean 时运行 Claude Code 深审。
3. `.github/workflows/claude-code.yml`：处理 `@claude` 提及。

Ordo 自带的 `.github/workflows/ai-review.yml` 本次**未作为激活工作流直接覆盖接入**：它从默认分支 `main` 检出 `Makefile` 与 `.github/` 审查脚本，并使用独立 secret `ANTHROPIC_API_KEY`；在 Ordo 脚本随 release 进入 `main`、且 `ANTHROPIC_API_KEY` secret 配置完成之前直接启用会让所有 PR 的 `AI review` 检查失败。Ordo 的审查实现（`.github/ai_review.py`、`.github/review/`、`REVIEW.md`）与 `Makefile` 的 `review-*` 目标已完整落地并通过自测，供后续切换 CI 与本地协议使用。

### Ordo review 协议与本地 autofix 工具

- 审查规则与发现严重级别定义在 `REVIEW.md`（阻塞项 `blocker` 与建议项 `suggestion` 等，发现 ID 形如 `F001`）。
- 在 Ordo review 发布结果后，可用以下 Makefile 任务处理评论与线程（需要本机 `gh` 已登录且对仓库有写权限）：
  - `make review-dismiss FINDING=F001 REASON='误报原因'`：本地调用 `.github/review_autofix.py` 记录/驳回发现；也可按 PR 摘要评论说明评论 `/review dismiss F001: 原因`（单行、原因最长 500 字符，由 `ai_review.py` 在 Ordo review 工作流中消费）。
  - `make review-threads`：列出 PR 上未解决的 review 线程。
  - `make review-resolve THREAD=<thread-id> REPLY='回复说明'`：回复并 resolve 指定 review 线程（`make review-threads` 可列出未解决线程）。
  - `make review-watch` / `make review-unwatch` / `make review-wait` / `make review-restart`：手动控制当前分支 PR 的审查监听与重审。
- `.claude/hooks/review-autofix-*.sh` 与对应 `make review-autofix-*` 目标已入库，用于在会话内监听 `gh pr create` / 推送后的审查结果。Cygnus 默认 `.claude/settings.json` 只声明 `mattpocock-skills` 与 `pstack` 插件市场与启用项，未默认挂载这些会话 hooks（也未挂载 `bootstrap.sh`）；需要启用时可在会话内运行 `make review-watch`，或由维护者显式合并 hooks 配置。

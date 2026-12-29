# Git Flow、任务入口与审查工作流

分支模型、提交规范与 PR 规则以 `gitflow.toml` 为准，由 `.githooks/lib/lint_git.py` 执行（`--help` 列出全部子命令）。Python OOP/组合规则以 `python-rules.toml` 为准，由 `.githooks/lib/lint_python.py` 执行（`exclude = []`，全仓统一约束，无目录豁免）。

## 任务入口（Makefile）

治理任务统一通过根目录 `Makefile` 运行（`make help` 列出全部任务）：

- `make hooks`：启用本地 `core.hooksPath = .githooks`（也可执行 `bash .githooks/install.sh` 或 `uv run poe install-git-hooks`）。
- `make lint-git` / `make lint-python` / `make lint-python-staged`：本地分支/提交 lint 与 Python 规则 lint。
- `make lint-pull-request`：CI 使用的 PR 分支、目标、issue 链接与提交区间检查（读取环境变量 `HEAD_BRANCH`、`BASE_BRANCH`、`PR_BODY`）。
- `make test`（或 `make test-unit`）：用标准库 `unittest` 运行 Ordo 治理自测（`tests/test_ai_review.py`、`test_auto_mode.py`、`test_branch_lifecycle.py`、`test_lint_python.py`、`test_repo_layout.py`、`test_review_autofix.py`）。Cygnus 业务与仓库测试通过 `.github/scripts/validate.py`（CI `validate.yml` 的 `python-tests` 等检查）运行。
- `make bootstrap-dry-run` / `make bootstrap`：预览 / 执行 GitHub 远端与标签/rulesets 自举（Cygnus 默认只手动运行，详见下文）。

`.githooks/` 下的 `commit-msg`、`pre-commit`、`pre-push` 钩子均调用对应的 `make hook-*` 目标；`issue-branch-lifecycle.yml` 调用 `make lifecycle-pr`、`lifecycle-issue`、`lifecycle-deleted-ref`、`lifecycle-sweep`（实现位于 `.github/scripts/branch_lifecycle.py`）。


## 合并流程

| 分支 | 从哪来 | 合并到 | 合并方式 | 生命周期 |
| --- | --- | --- | --- | --- |
| `main` | — | — | — | 长期受保护分支，只接收 `release/*`、`hotfix/*` 的合并以及同步回 `develop` |
| `develop` | `main`（初始化） | — | — | 长期受保护分支，只接收 `feature/*` 和 `main` 的合并 |
| `feature/*` | `develop` | `develop` | squash | 短期分支，合并后跟随 issue 关闭自动删除 |
| `release/*` | `develop` | `main`（在 `main` 上打 tag） | squash | 短期分支，合并后跟随发布 issue 关闭自动删除 |
| `hotfix/*` | `main` | `main`（在 `main` 上打 tag） | squash | 短期分支，合并后跟随修复 issue 关闭自动删除 |
| `support/*` | `main` | 不合并 | — | 旧大版本维护分支，不属于短期分支，不自动删除 |

## 短期分支只能跟随 issue 删除（禁止手动删除）

`feature/*`、`release/*`、`hotfix/*` 是短期分支，**不允许人工手动删除**，只能跟随 issue 关闭由 GitHub Actions 自动删除：

- 合并 PR 时**不要**加 `--delete-branch`，也不要执行 `git push origin --delete <branch>` 或在 GitHub 网页点击删除分支按钮。
- 本地 `pre-push` 钩子直接拒绝删除这三类分支（以及受保护的 `main`/`develop`）。
- 仓库的 `delete_branch_on_merge` 由自举脚本保持为 `false`，确保分支不会在 PR 合并时被 GitHub 自动删掉。
- **网页/API 误删看门狗**：若有人在 GitHub 网页或 API 手动删掉一个短期分支，只要它关联的 issue 中有确认处于 `OPEN` 状态的（查询状态未知的 issue 不触发恢复，避免误恢复），工作流监听 `delete` 事件会优先用 open PR 的 `headRefOid` 把分支**恢复回来**；当 PR 因分支被删而已被 GitHub 自动关闭时，回退到该分支在本仓库最新一条非 fork PR 的 `headRefOid`，并在 issue 下留言提醒。

> 注：为什么不只用 GitHub ruleset 限制删除？因为 GitHub 不允许在个人（User）名下仓库的 ruleset `bypass_actors` 中放行内置 `GitHub Actions`（API 返回 422：`Actor GitHub Actions integration must be part of the ruleset source or owner organization`）。因此这里采用“本地钩子拦截 + `delete_branch_on_merge=false` + `delete` 事件自动恢复 + 定时清扫”的组合，在个人仓库和组织仓库中都可靠生效。

### 自动删除流程（`issue-branch-lifecycle.yml`）

Issue 本身只做**关闭**（保留可追溯记录，不做物理删除）；关闭 issue 会驱动对应短期分支的删除。

工作流 `.github/workflows/issue-branch-lifecycle.yml` 通过 `concurrency` 分组串行执行（运行中的任务不会被新任务取消；`delete` 看门狗按分支独立分组，避免被清理任务挤掉）。注意 GitHub 每组只保留一个 pending 任务，极端密集事件下较早排队的 `pull_request` 任务可能被后来的任务顶掉，因此每次清扫（`--sweep` / `--issue`）也会兜底补关「近 24 小时内合并、远端分支仍存在且当前 tip 仍等于该 PR 的 `headRefOid`、描述含关闭关键字」的 PR 关联 issue（既补漏关，又不会误关人工重开或同名分支重建后新工作的 issue）。处理的事件包括：

1. PR 关闭且已合并（目标分支为 `main` 或 `develop`）：
   - 若 PR 描述含关闭关键字（如 `Closes #12`，规则见 `gitflow.toml` 的 `closing_patterns`），自动关闭对应的当前仓库 issue（合入非默认分支时 GitHub 不会自动关，由此补齐），随后进入分支清理。
2. issue 被关闭（无论是 PR 合并自动关闭，还是人工在 GitHub 网页关闭）：
   - 触发针对关联 issue 的分支清理（同时执行上述兜底补关）。
3. 定时任务（每小时 `17 * * * *`）与手动触发（`workflow_dispatch`）：
   - 执行全量清扫（`--sweep`），兜底恢复「存在本仓库 open PR 但远端分支已缺失、且关联 issue 有确认 OPEN」的短期分支（作为 `delete` 事件看门狗失败或丢失时的兜底），并兜底补关上述漏关的 issue 后自动回收所有满足删除条件的遗留短期分支。

分支删除的判定条件（在 `--pr` / `--issue` / `--sweep` 中一致）：

- 分支是 `feature/*`、`release/*`、`hotfix/*`（在 `gitflow.toml` 中标记 `short_lived = true`）；
- 分支与 issue 的关联至少命中一个来源：
  - 本仓库（非 fork）open PR 的描述中对 issue 使用了关闭关键字（`Closes #N` 等）；
  - 本仓库（非 fork）closed/merged PR 的描述中含关闭关键字，且该 PR 的 `headRefOid` 等于分支当前 tip（防止同名重建的新分支被旧 PR 误删）；
  - 分支名包含 `issue-<N>`（如 `feature/issue-42-login`）；
  - 若没有任何关联 issue，则保留不删（避免误删手工创建的临时分支）；
- 所有关联 issue 均确认为 `CLOSED` 状态（一个分支关联多个 issue 时，等全部关闭才删；查询失败或引用了 PR 编号导致状态未知时保留不删）；
- 该分支当前没有任何处于 `OPEN` 状态的 PR（有 open PR 引用则保留，等 PR 关闭后再清理）。

满足条件删除分支后，脚本会在关联 issue 下留言记录已删除的分支名（带去重标记），便于追溯。

## 典型工作流

### Feature

1. 建 issue（如 `#42`）。
2. 从 `develop` 拉分支：`git switch -c feature/login origin/develop`（或 `feature/issue-42-login`）。
3. 开 PR：`feature/login` → `develop`，描述含 `Closes #42`。
4. CI 与 AI 审查通过后 **Squash and merge**（不加 `--delete-branch`）。
5. 工作流自动关闭 `#42` 并删除远端 `feature/login` 分支；本地分支可自行 `git branch -D` 清理。

### Cygnus 实验预发布

提交训练服务器的实验必须来自 `release/<x.y.z>`，包括 smoke、pilot、正式训练和续训。执行顺序如下。

1. 在 `feature/*` 完成开发、测试、计划生成和只读预检，通过 PR 合入 `develop`。禁止从 feature 分支直接提交实验。
2. 从 `develop` 切出版本化 release 分支并推送。按下节建立面向 `main` 的发布 PR，在描述里关联实验 issue。实验验收前用 `Refs #N`，不要提前关闭实验票据。
3. 提交服务器前在干净的 release 工作树执行 `uv run poe check-experiment-release`，将输出的分支与完整 SHA 记入发布 PR，只提交该版本。服务器使用同一 release 分支或按该 SHA 固定检出。后者需要本地已获取指向该 SHA 的 `origin/release/<x.y.z>` 引用。训练启动器会在创建运行目录前复查。
4. 在发布 PR 中记录运行 ID、证据及验收结论。代码发生变化后更新 release 提交和记录，重新验证受影响的实验。验收后再按发布流程合入 `main` 并打标签。

### Release（`develop` → `main`）

模板按 Git Flow 要求 `main` 只接收 `release/*` 与 `hotfix/*` 的 PR（不允许 `develop` 直接作为 PR head 合入 `main`）：

1. 建发布 issue（如 `#3`），从 `develop` 拉 `release/<x.y.z>` 并推送。
2. 开 PR：`release/<x.y.z>` → `main`，描述含 `Closes #3`（关联发布 issue）。
3. CI 与 AI 审查通过、所有评审线程 resolved 后 **Squash and merge**。
   - 合入默认分支 `main` 时 GitHub 会自动关闭 `#3`，`issue-branch-lifecycle` 随即自动删除远端 `release/<x.y.z>` 分支。
4. 在 `main` 的合并提交上打 tag（不要依赖短期分支仍存在）：
   `git fetch origin main && git tag v<x.y.z> origin/main && git push origin v<x.y.z>`。
5. 回同步 `main` → `develop`：因为 `release/*` 用的是 squash 合并，`main` 会多出一个不在 `develop` 历史里的提交。直接开 `main` → `develop` 的同步 PR：
   - `gitflow.toml` 的 `pull_request.sync_prs` 已放行 `main` → `develop`（跳过 head 分支命名与 commit range 检查，仍要求描述含 issue 链接）；
   - 描述用 `Refs https://github.com/<owner>/<repo>/issues/<N>`（纯 URL 满足 issue 链接要求，但不会触发关闭 issue 或分支清理）；
   - **必须用 Create a merge commit（merge commit）合并**，使 `main` 成为 `develop` 的祖先，避免两边长期分叉。

### Hotfix（`main` → `main`）

与 Release 相同：`hotfix/<x.y.z>` 从 `main` 拉出 → PR 到 `main`（`Closes #N`）→ squash merge → 在 `main` 打 tag → 开 `main` → `develop` 同步 PR（merge commit 合并）。`hotfix/<x.y.z>` 在 `#N` 关闭后自动删除。

## AI 检查与 review autofix

Cygnus 当前 CI 审查由以下既有工作流执行（均产出可成功运行的检查）：

1. `.github/workflows/pr-agent.yml`：PR-Agent 快审（`GLM_CODING_PLAN_API_KEY` 主链与 `KIMI_CODING_PLAN_API_KEY` 兜底）并产出结构化 gate 结果（检查名 `PR Agent (GLM, Kimi fallback)` 等）。
2. `.github/workflows/claude-review.yml`：在快审 clean 时运行 Claude Code 深审并发布结构化结果（`Validate clean structured review`）。
3. `.github/workflows/claude-code.yml`：处理 PR/issue 评论中的 `@claude` 提及。

Ordo 的两阶段审查编排模块（`.github/scripts/ai_review.py`、`.github/scripts/review/`、`REVIEW.md`）与审查后 autofix 模块（`.github/scripts/review_autofix.py`、`.github/scripts/review/autofix.py`）已完整入库并通过自测；独立的 `ai-review.yml` 工作流暂未启用（它依赖默认分支 `main` 上已有的脚本与额外 secret），CI 审查切换留待后续单独变更。

维护者与本地会话可用以下 Makefile 任务处理审查发现与监听（需要本机 `gh` 已登录）：

- `make review-dismiss FINDING=F001 REASON='误报原因'`：驳回误报；也可在 PR 摘要下评论单行 `/review dismiss F001: 原因`（原因最长 500 字符，由 Ordo `ai_review.py` 协议消费）。
- `make review-threads`：列出 PR 上未解决的 review 线程。
- `make review-resolve THREAD=<thread-id> REPLY='回复说明'`：回复并 resolve 指定线程。
- `make review-watch` / `make review-unwatch` / `make review-wait` / `make review-restart`：手动控制当前分支 PR 的审查监听与重审。

`.claude/hooks/review-autofix-*.sh` 与对应 `make review-autofix-*` 目标已入库。Cygnus 默认 `.claude/settings.json` 只声明插件市场与启用项，未默认挂载这些会话 hooks（也未挂载 `bootstrap.sh`），因此打开会话不会自动修改 `~/.claude/settings.json` 或远端仓库设置。

## 初始化新仓库

Cygnus 仅手动运行自举。先执行 `make bootstrap-dry-run` 查看将要修改的远端设置。自举包括以下操作。

- 启用本地 hooks（`core.hooksPath = .githooks`）；
- 创建并推送 `develop` 分支（若远端不存在）；
- 关闭仓库的 `delete_branch_on_merge`（分支删除统一交给 issue 生命周期）；
- 创建缺失的 triage 标签与 `pr-agent:clean`、`review:rethink` 标签；
- 应用 `.github/rulesets/*.json`；
- 写入缺失的 Actions secret `GLM_CODING_PLAN_API_KEY`（读取环境变量或根目录 gitignored `.env`）；
- 安装缺失的 Claude 插件（`mattpocock-skills`、`pstack`）。

也可以手动执行：

```sh
make bootstrap            # 立即执行
make bootstrap-dry-run    # 预览
```

凭证与套餐要求：

- 本地需要已登录且有目标仓库 admin 权限的 `gh` CLI（`gh auth status` 可检查）。
- 若 `gh auth token` 权限不足（如 fine-grained PAT），在 `.env` 中设置 `GH_ADMIN_TOKEN`（需 Administration、Secrets、Issues 读写权限，供 rulesets、标签和 Actions secrets 使用）。
- **私有仓库 + 个人 Free 套餐**：GitHub 只在公开仓库（Free）或 Pro/Team 及以上套餐下启用 rulesets。私有 Free 仓库需先升级 GitHub Pro 或改为公开仓库，rulesets 才会生效。
- GitHub 模板不会复制 secrets，而 `GLM_CODING_PLAN_API_KEY` 的值在 GitHub 上不可读回，因此新仓库需要在本机环境变量或 `.env` 中提供一次。`GITHUB_TOKEN` 本身没有管理 rulesets 和仓库 Actions secrets 的权限，所以不使用工作流里的 `GITHUB_TOKEN` 做这一步。

## 修改规则

改 `gitflow.toml` 即可，linter、hooks 与 CI 都读取同一份文件。ruleset 改动编辑 `.github/rulesets/*.json` 后预览并重跑 `make bootstrap-dry-run` / `make bootstrap`。

## Python 提交前检查

`pre-commit` 通过 `make hook-pre-commit` 除分支名外，还会用 `lint_python.py --staged` 检查暂存区 `.py` 文件的 Python OOP/组合规则（参数与覆盖范围说明见 `python-rules.toml` 头部注释，规则码见 `lint_python.py` docstring）。CI 的 `git-flow` 与 `contribution-policy` 通过 `make lint-python`（或同一 `lint_python.py`）检查全量 `.py` 文件，`exclude = []` 下所有违规均阻断检查。测试入口同样要求 `unittest.TestCase` 方法（模块级 `def` 除 `main` 外均不允许），业务单元测试由 Validate 的 `python-tests` 运行。

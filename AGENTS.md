# Agent Guide

- **Issue tracker** — issues and specs live as GitHub issues via `gh`: `docs/agents/issue-tracker.md`.
- **Triage labels** — canonical role strings and `/wayfinder` ticket-type labels: `docs/agents/triage-labels.md`.
- **Contribution policy** — Git Flow branches, Conventional Commits, issue-linked pull requests: `docs/agents/contribution-policy.md`. Install local hooks once with `bash scripts/install_git_hooks.sh` (or `make hooks`).
- **Git Flow & task runner** — `gitflow.toml`, `Makefile` targets (`make help`), local hooks and `issue-branch-lifecycle.yml`: `docs/agents/git-flow.md`. PR 到 `develop` 使用 squash，不加 `--delete-branch`。
- **Python OOP 规则与 auto mode** — `python-rules.toml`（`make lint-python`）与 `auto-mode.toml`（仅手动 `make auto-mode` 同步，SessionStart 不自动写用户 settings）：`docs/agents/python-standards.md` 与 `docs/agents/auto-mode.md`。
- **AI review 与 autofix** — 深审与快审协议、评论 dismiss / 线程 resolve 及本地 review watch：`REVIEW.md` 与 `docs/agents/git-flow.md`（Ordo review 命令入口见 `make help`）。Cygnus 当前默认分支 CI 快审/深审仍由 `.github/workflows/pr-agent.yml` 与 `.github/workflows/claude-review.yml` 执行。
- **Domain docs** — one `GLOSSARY.md` and root `docs/adr/`: `docs/agents/domain.md`.
- **Workspace and validation** — worktree isolation, handoff, and `scripts/validate.py` scopes: `docs/agents/workspace-protocol.md`.
- **Python standards** — the mechanical rules gate: `docs/agents/python-standards.md`.
- **Gradient-policy research** — mandatory Lean 4 formalization, claim-to-theorem traceability, trust boundaries, proof completion gates: `docs/agents/gradient-policy-formalization.md`.
- **RLCR paper wiki** — `docs/wiki/rlcr/README.md`.
- **Related-paper wiki** — `docs/wiki/related/README.md`.
- **Completion and review** — completion states and review limits: `docs/agents/completion-protocol.md`; requirement-to-runtime trace: `docs/agents/requirement-to-runtime-trace.md`.
- **Document policy** — what belongs in the tracked tree: `docs/agents/document-policy.md`.

**Issues come first.** Create the GitHub issue once the requirement is clear from the conversation, then implement, then open the pull request. Before opening a pull request, confirm the issue exists and reference it per the contribution policy. PR 描述需同时满足 `contribution-policy`（如 `Closes #N`）与 `gitflow.toml`（完整 issue URL 或 closing reference）规则。

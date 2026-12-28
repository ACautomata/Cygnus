# Agent Guide

- **Issue tracker** — issues and specs live as GitHub issues via `gh`: `docs/agents/issue-tracker.md`.
- **Triage labels** — canonical role strings and `/wayfinder` ticket-type labels: `docs/agents/triage-labels.md`.
- **Contribution policy** — Git Flow branches, Conventional Commits, issue-linked pull requests: `docs/agents/git-flow.md` and `gitflow.toml`. Install local hooks once with `uv run poe install-git-hooks` (or `bash .githooks/install.sh` / `make hooks`).
- **Entry points** — discover commands with `uv run cygnus --help` and launcher tasks with `uv run poe --help`. Governance and review tasks run through the `Makefile` (`make help`). See README.md for source deployments.
- **Training server** — experiments are prereleases. Submit only from `release/<x.y.z>` (or `release/<issue>-<slug>`). Run `uv run poe check-experiment-release` before submission. See `docs/agents/git-flow.md`.
- **Domain docs** — one `GLOSSARY.md` and root `docs/adr/`: `docs/agents/domain.md`.
- **Workspace and validation** — worktree isolation, handoff, and `.github/scripts/validate.py` scopes: `docs/agents/workspace-protocol.md`.
- **Python standards** — Ordo pre-commit and CI OOP rules in `python-rules.toml` (`make lint-python`). Auto mode soft-deny config lives in `auto-mode.toml` and `docs/agents/auto-mode.md` (synced only by explicit `make auto-mode`, never automatically at SessionStart).
- **AI review and autofix** — review policy and finding protocol: `REVIEW.md`. Active CI reviewers are `.github/workflows/pr-agent.yml` and `.github/workflows/claude-review.yml` (plus `claude-code.yml` for `@claude` mentions). Ordo review/autofix scripts and `make review-*` tasks are documented in `docs/agents/git-flow.md`.
- **Gradient-policy research** — mandatory Lean 4 formalization, claim-to-theorem traceability, trust boundaries, proof completion gates: `docs/agents/gradient-policy-formalization.md`.
- **RLCR paper wiki** — `docs/wiki/rlcr/README.md`.
- **Related-paper wiki** — `docs/wiki/related/README.md`.
- **Completion and review** — completion states and review limits: `docs/agents/completion-protocol.md`; requirement-to-runtime trace: `docs/agents/requirement-to-runtime-trace.md`.
- **Document policy** — what belongs in the tracked tree: `docs/agents/document-policy.md`.

**Issues come first.** Create the issue before implementation and link it in the PR (`Closes #N` or full issue URL `https://github.com/<owner>/<repo>/issues/<N>`; use `Refs <url>` when merging must not close the issue yet). Use `gitflow.toml` for branch and commit rules and `REVIEW.md` for review. Run `make lint-git` and `make lint-python`. Squash feature, release and hotfix PRs. Merge `main` back into `develop` with a merge commit. Leave short-lived branch deletion to the issue lifecycle workflow.

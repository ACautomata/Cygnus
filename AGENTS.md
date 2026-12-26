# Agent Guide

- **Issue tracker** — issues and specs live as GitHub issues via `gh`: `docs/agents/issue-tracker.md`.
- **Triage labels** — Ordo triage roles: `docs/agents/triage-labels.md`.
- **Contribution policy** — Git Flow branches, Conventional Commits, issue-linked pull requests: `docs/agents/git-flow.md`. Install local hooks once with `uv run poe install-git-hooks`.
- **Entry points** — discover commands with `uv run cygnus --help` and launcher tasks with `uv run poe --help`. See README.md for source deployments.
- **Training server** — experiments are prereleases. Submit only from `release/<x.y.z>`. Run `uv run poe check-experiment-release` before submission. See `docs/agents/git-flow.md`.
- **Domain docs** — one `GLOSSARY.md` and root `docs/adr/`: `docs/agents/domain.md`.
- **Workspace and validation** — worktree isolation, handoff, and `.github/scripts/validate.py` scopes: `docs/agents/workspace-protocol.md`.
- **Python standards** — Ordo pre-commit and CI rules in `python-rules.toml`.
- **Gradient-policy research** — mandatory Lean 4 formalization, claim-to-theorem traceability, trust boundaries, proof completion gates: `docs/agents/gradient-policy-formalization.md`.
- **RLCR paper wiki** — `docs/wiki/rlcr/README.md`.
- **Related-paper wiki** — `docs/wiki/related/README.md`.
- **Completion and review** — completion states and review limits: `docs/agents/completion-protocol.md`; requirement-to-runtime trace: `docs/agents/requirement-to-runtime-trace.md`.
- **Document policy** — what belongs in the tracked tree: `docs/agents/document-policy.md`.

**Issues come first.** Create the issue before implementation and link it in the PR.
Use `gitflow.toml` for branch and commit rules, `REVIEW.md` for review. Run
`python3 .githooks/lib/lint_git.py check` and `python3 .githooks/lib/lint_python.py`.
Squash feature, release and hotfix PRs. Merge main back into develop with a merge commit.
Leave short-lived branch deletion to the issue lifecycle workflow.

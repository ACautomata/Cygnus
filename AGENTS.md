# Agent Guide

- **Issue tracker** — issues and specs live as GitHub issues via `gh`: `docs/agents/issue-tracker.md`.
- **Triage labels** — canonical role strings and `/wayfinder` ticket-type labels: `docs/agents/triage-labels.md`.
- **Contribution policy** — Git Flow branches, Conventional Commits, issue-linked pull requests: `docs/agents/contribution-policy.md`. Install local hooks once with `bash scripts/install_git_hooks.sh`.
- **Domain docs** — one `GLOSSARY.md` and root `docs/adr/`: `docs/agents/domain.md`.
- **Workspace and validation** — worktree isolation, handoff, and `scripts/validate.py` scopes: `docs/agents/workspace-protocol.md`.
- **Python standards** — the mechanical rules gate: `docs/agents/python-standards.md`.
- **Gradient-policy research** — mandatory Lean 4 formalization, claim-to-theorem traceability, trust boundaries, proof completion gates: `docs/agents/gradient-policy-formalization.md`.
- **RLCR paper wiki** — `docs/wiki/rlcr/README.md`.
- **Related-paper wiki** — `docs/wiki/related/README.md`.
- **Completion and review** — completion states and review limits: `docs/agents/completion-protocol.md`; requirement-to-runtime trace: `docs/agents/requirement-to-runtime-trace.md`.
- **Document policy** — what belongs in the tracked tree: `docs/agents/document-policy.md`.

**Issues come first.** Create the GitHub issue once the requirement is clear from the conversation, then implement, then open the pull request. Before opening a pull request, confirm the issue exists and reference it per the contribution policy.

# Agent Guide

## Agent skills

### Issue tracker

Issues and specs live as GitHub issues, driven with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical triage roles keep their default label strings (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`); `/wayfinder` adds the `wayfinder:` ticket-type labels. See `docs/agents/triage-labels.md`.

### Contribution policy

Git Flow branch model (`feature/*`, experiment-as-`release/*`, `hotfix/*`,
plus the coordinator's `ticket/<n>` and `integration/<spec>`), Conventional
Commits subjects and pull-request titles, and the requirement that every pull
request references a real GitHub issue: see `docs/agents/contribution-policy.md`.

**Issues come first.** Users may forget to create one. Create the issue as soon
as the requirement is clear from the conversation, then implement, then open
the pull request. Before opening a pull request, confirm the corresponding
issue exists; if it does not, create it first and reference it (`Closes #N`,
`Refs #N`, or `Part of #N` per the policy's base-branch rules).

Local Git hooks give fast feedback only: `bash scripts/install_git_hooks.sh`.
The pull-request `contribution-policy` check is the enforcement layer.

### Domain docs

single-context — one root `GLOSSARY.md` and root `docs/adr/`. See `docs/agents/domain.md`.

### Workspace and validation

Fixed ticket worktrees, serialized coordinator merges, handoff contents, and layered validation scopes: see `docs/agents/workspace-protocol.md`. The shared validation entry point is `scripts/validate.py`.

### Python standards gate

Mechanical Python-standard rules, exemptions, and the incremental baseline. See `docs/agents/python-standards.md`.

### Gradient-policy research

Mandatory Lean 4 formalization, claim-to-theorem traceability, trust boundaries, and proof completion gates for gradient-policy research: see `docs/agents/gradient-policy-formalization.md`.

### RLCR paper wiki

RLCR paper claims, reward theory, methods, and experiment comparisons: see `docs/wiki/rlcr/README.md`.

### Completion and review

Four completion states, ready-for-review limits, closing conditions, and the requirement-to-runtime trace: see `docs/agents/completion-protocol.md` and `docs/agents/requirement-to-runtime-trace.md`.

## Document policy

Document categories, admission criteria, and out-of-tree rules: see `docs/agents/document-policy.md`.

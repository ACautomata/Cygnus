# Workspace, Merge, and Validation Protocol

Single source of truth for how spec work is isolated, handed off, merged, and
validated. Always-loaded agent instructions (`AGENTS.md`) only point here; they
do not restate these rules.

## Precedence

Existing session-level worktree instructions take precedence over any generic
instruction to attach to a new worktree. Per-ticket isolation is satisfied by
the coordinator's pre-created worktree; an implementer never needs to create or
switch worktrees itself.

## Coordinator

- Before dispatch, the coordinator creates or assigns an isolated ticket worktree
  at a fixed absolute path, on branch `ticket/<n>` based on the integration
  branch (`integration/<spec>`).
- Ordinary merges are performed serially by the coordinator in the integration
  worktree. Only one writer touches the integration worktree at a time.
- A separate merger agent is used only when conflict resolution needs
  independently reviewable judgment. That agent receives a fixed worktree and
  no concurrent writers may touch it while it works.
- After each merge, run the affected tests and the shared production-contract
  tests (the `merge` scope of `scripts/validate.py`).
- Run full validation once at integration completion, and again only when later
  integration changes invalidate that earlier full result.

## Implementer

- Work only at the fixed absolute worktree path assigned by the coordinator.
- Never call `EnterWorktree` or `ExitWorktree`, never attach to, enter, or
  switch to another worktree, and never write outside the assigned directory.
- Commit on the assigned branch.

## Handoff

A handoff report must include:

- the exact branch,
- the exact commit SHA,
- the targeted checks run and their results,
- unresolved failures,
- known integration boundaries.

A completion notification alone is not a handoff and is not sufficient to
merge. The coordinator merges only a known revision from a complete handoff.

## Background work

Background work is awaited through completion notifications. Do not poll
teammate status, logs, or worktrees to decide whether work is complete.

## Layered validation

`scripts/validate.py` is the single validation facade shared by local runs and
pull-request CI. Its scopes are:

- `ticket`: fast, targeted checks during implementation (no full test suite).
- `merge`: affected tests plus shared production-contract tests after each
  merge.
- `full`: complete Python regression plus every deterministic check, run once
  at integration completion.
- `proof`: proof checks only.

A skipped check is evidence of a limited run and is never reported as passed.

## Related protocols

- Document policy (ticket #158): durable document categories and layout rules;
  transient exploration, coordination, ticket handoffs, and per-spec reports
  stay outside the tracked document tree.
- Proof-build protocol (ticket #156): reusable Lean dependency cache and
  per-worktree project build outputs.

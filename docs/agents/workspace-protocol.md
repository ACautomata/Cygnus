# Workspace, Merge, and Validation Protocol

Agent operating rules for isolating, handing off, merging, and validating
work. Branch naming, commit subjects, and issue-linked pull requests are owned
by `docs/agents/git-flow.md`; durable document placement by the
document policy in `docs/agents/document-policy.md`; gradient-policy proof
obligations by `docs/agents/gradient-policy-formalization.md`.

## Precedence

Existing session-level worktree instructions take precedence over any generic
instruction to attach to a new worktree. Per-ticket isolation is satisfied by
the coordinator's pre-created worktree; an implementer never needs to create or
switch worktrees itself.

## Coordinator

- Before dispatch, the coordinator creates or assigns an isolated ticket worktree
  at a fixed absolute path, on branch `feature/<issue>-<slug>` based on
  `develop`.
- Ordinary merges are performed serially by the coordinator in the `develop`
  worktree. Only one writer touches the `develop` worktree at a time.
- A separate merger agent is used only when conflict resolution needs
  independently reviewable judgment. That agent receives a fixed worktree and
  no concurrent writers may touch it while it works.
- After each merge, run the affected tests and the
  shared production-contract tests (the `merge` scope of `.github/scripts/validate.py`).
- Run full validation once at `develop` integration completion, and again only when later
  `develop` changes invalidate that earlier full result.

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

Use `uv run cygnus --help` and `uv run poe --help` to inspect the installed CLI and tasks in the assigned worktree.

Do not test documentation content, headings, links, counts or layout. Exercise runtime behavior and keep machine inputs in configuration files.

`.github/scripts/validate.py` runs tests, shell checks and proof checks. Ordo handles Git and Python lint separately. The facade docstring defines the scopes (`ticket`, `merge`, `full`,
`proof`). A skipped check is evidence of a limited run and is never reported as
passed.

## Proof-build protocol and CI cache

Lean dependency preparation and Frontier compilation are implemented by
`proofs/tools/prepare_proofs.py`; the `proof` CI job in
`.github/workflows/validate.yml` records the cache-hit flag and elapsed seconds
in `GITHUB_STEP_SUMMARY`. Report cold and warm proof-build timings separately;
do not claim a speedup without them.

# Workspace, Merge, and Validation Protocol

Single source of truth for how spec work is isolated, handed off, merged, and
validated. Always-loaded agent instructions (`AGENTS.md`) only point here; they
do not restate these rules.

## Where this sits in Git Flow

Branch naming, commit subjects, and issue-linked pull requests are owned by
`docs/agents/contribution-policy.md`. This section only records how the
coordinator's branches compose with them:

- Development happens on `feature/<issue>-<slug>` branches. The coordinator
  merges them serially into **`develop`**. There is no `ticket/<n>` or
  `integration/<spec>` in the new model; those names are grandfathered for
  pre-existing branches only.
- An experiment cuts `release/<issue>-<experiment>` from `develop` and carries
  its training, evaluation, and evidence.
- When the experiment evidence is accepted, the release merges into `main`
  **and** back into `develop`.
- Only `release/*` and `hotfix/*` target `main`. A non-experiment change (CI
  fix, documentation, small bug fix) goes from `feature/<issue>-<slug>` to
  `develop`; it does not need a release branch.

Experiment logs and final run records are published to GitHub Releases and
large artifacts stay on persistent mounted volumes; neither enters Git.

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
- After each merge, run the affected tests and the shared production-contract
  tests (the `merge` scope of `scripts/validate.py`).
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

`scripts/validate.py` is the single validation facade shared by local runs and
pull-request CI. Its scopes are:

- `ticket`: fast, targeted checks during implementation (no full test suite).
- `merge`: affected tests plus shared production-contract tests after each
  merge.
- `full`: complete Python regression plus every deterministic check, run once
  at `develop` integration completion.
- `proof`: proof checks only.

A skipped check is evidence of a limited run and is never reported as passed.

## Proof-build protocol and CI cache

Gradient-policy research must also satisfy the claim-to-theorem and trust-base
requirements in `docs/agents/gradient-policy-formalization.md`; a successful build alone
does not discharge those research obligations.

Lean dependency preparation and Frontier compilation are separate steps, both
implemented by `scripts/prepare_proofs.py` (ticket #156):

- Dependency artifacts are fetched with `lake exe cache get` and then completed
  with `lake build Mathlib` in a writable staging directory, so dependency
  package artifacts (including package build targets such as proofwidgets'
  widget) are finished before publication. The resulting packages tree is
  published read-only into a shared cache entry keyed by the exact
  `proofs/lean-toolchain` and `proofs/lake-manifest.json` contents.
  Preparation never runs `lake update`, and a failure at either step is
  reported and never cached.
- Frontier build outputs stay in the invoking worktree's `proofs/.lake/build`.
- The pytest session-scoped `frontier_build` fixture prepares once per session;
  proof audits consume that result and fail when preparation fails.

Local runs and CI use the same command:

```bash
uv run python scripts/validate.py --scope full --check proof
```

The `proof` job in `.github/workflows/validate.yml` installs the toolchain named
by `proofs/lean-toolchain` with elan, restores `~/.cache/cygnus-lean` with an
`actions/cache` key derived from `hashFiles('proofs/lean-toolchain',
'proofs/lake-manifest.json')`, runs the facade command above, and saves the
dependency cache only when the job succeeds. Frontier is always built on the
current checkout; only dependency artifacts are cached. The job has an explicit
timeout, and a proof run that collects no proof tests fails rather than passing.

Cold-preparation and warm-reuse evidence is recorded in the job's GitHub Actions
summary (`GITHUB_STEP_SUMMARY`): the cache hit flag, the proof check outcome,
and the elapsed seconds. A cold run has no restored cache entry for the current
identity; a warm run restores that entry. Report the two timings separately and
do not claim a speedup without them.

## Related protocols

- Document policy (ticket #158): durable document categories and layout rules;
  transient exploration, coordination, ticket handoffs, and per-spec reports
  stay outside the tracked document tree.

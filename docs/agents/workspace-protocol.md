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
  at a fixed absolute path, on branch `feature/issue-<N>-<slug>` based on
  `develop` (or another `feature/<kebab-case>` branch accepted by Sagittarius).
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

`.github/scripts/validate.py` runs tests, shell checks and proof checks.
Sagittarius CI (`git-flow-lint.yml`, job `git-flow`) and plugin hooks own Git Flow,
commit and PR issue-link checks; Python AST lint runs via
`.github/scripts/lint_python.py` (`make lint-python`, CI job `python-lint`).
The facade docstring defines the scopes (`ticket`, `merge`, `full`,
`proof`). A skipped check is evidence of a limited run and is never reported as
passed.

## Proof-build protocol and CI cache

Lean dependency preparation and Frontier compilation are implemented by
`proofs/tools/prepare_proofs.py`; the `proof-build` CI job in
`.github/workflows/validate.yml` records the cache-hit flag and elapsed seconds
in `GITHUB_STEP_SUMMARY`. Report cold and warm proof-build timings separately;
do not claim a speedup without them.

## Proof coverage in development and CI

For exploration, record the mathematical domain, parameter mapping and open
obligations. Inspect the current manifest with
`uv run python -m cygnus.cli.proof_bindings | jq '.relations[] | {id, conditions, tests}'`.
An exploratory listing does not run the proofs or the tests.

For merge, run `uv sync` to install the locked development dependencies, then
`uv run python .github/scripts/validate.py --scope full`. Require the Python regression
suite, full Lean build and audits, and the reward-identity check, which now
covers all relations, inventory and declared consistency tests. Inspect the
inventory separately with
`uv run python -m cygnus.cli.proof_inventory reports/reward-identity.json`.
The inventory qualifies theorem names with namespaces only. For a named
section or namespace, close the matching name or dotted suffix with `end`.
Use bare `end` for an anonymous section or a `mutual` block. An unmatched
ending reports the file and line.

In CI, `proof-build` runs the Lean and reward-identity checks with read-only
access to repository contents. The required `proof` job runs on a fresh
runner after `proof-build`. It explicitly fails for a failed, skipped or
cancelled build. Unless validation was cancelled, its first step uses
`GH_TOKEN` to read review evidence before checkout or dependency installation.
Neither checkout persists credentials. Only a successful build and a passing
review check can satisfy `proof`. Both jobs attempt to upload their reports
even on failure. Each artifact (`reward-identity` and `proof-review`) contains
its JSON report and Markdown summary.

After checking out the PR head with full history, `proof` runs
`uv run python -m cygnus.cli.proof_review --pr "$RUNNER_TEMP/pr.json"` with
the event's base and head commits and GitHub's current PR body, author and
paginated reviews. The report keeps the event `base` SHA for CI approval
even if the target branch advances. It compares proof manifests, policies
and paths from the unique `merge_base` to `head`, excluding changes
made only on the target branch. Missing or multiple merge bases block review.
A new PR target, a change to either repository or branch name, or a different
head commit invalidates the run.

When the root `pyproject.toml`, `uv.lock`, `uv.toml` or `.python-version`
changes, the collector uses a temporary environment with the merge base's
locked production dependencies. Both snapshots import the archived sources.
A failed dependency sync or module import blocks review.

A local fixture can diagnose a diff but cannot establish
approval. Include each reported change ID in a visible PR body line outside
HTML comments using this format.

    Proof-review: id1,id2 | why this is valid | https://github.com/owner/repo/actions/runs/123

Group IDs only when the same explanation and evidence apply. For refactoring,
explain semantic equivalence and link regression results. For retirement,
update the independent policy and justify each exclusion.

### Independent review of the current head

For any reported change, including edits to test sources, obtain one of the
following decisions on the current head SHA.

- A **human reviewer** other than the author submits an `APPROVED` review
  on GitHub. The account must be a `User` and the review's
  `author_association` must be `OWNER`, `MEMBER` or `COLLABORATOR`.
  The gate checks the author's login and GitHub user ID when available.
  Only each reviewer's latest decision counts, even after a login change.
- For **CI approval**, the latest matching PR Agent `pull_request` run must
  succeed using the unchanged `.github/workflows/pr-agent.yml` in this
  repository and match the event's PR number, branches, base and head commits.
  The same run attempt must have exactly one successful PR Agent job and
  one successful `Validate clean structured review` job. Its unexpired
  `pr-agent-review-gate-<run_id>` artifact must match the published SHA-256
  digest and contain only `review-gate.json`. The version 1 record must
  match this repository, PR and head SHA and contain a boolean `proceed`.

For CI approval, the proof job reads the original `REVIEW` JSON recorded by
the runner for the `Check findings and model risk` step in the verified gate
job log. All four conditions must hold. Text comparisons ignore case and
surrounding whitespace.

| Field | Required value for proof approval |
| --- | --- |
| `key_issues_to_review` | An empty array `[]` |
| `security_concerns` | The string `No` |
| `relevant_tests` | The string `Yes` |
| `risk_level` | The string `low` or `medium` |

The `proceed` flag only controls automatic deep review, which still requires
low risk. A medium-risk review can satisfy the proof criteria with
`proceed=false`. A low-risk review with `relevant_tests=No` fails them
even with `proceed=true`.
The proof report records the two decisions separately, with a link to
the gate job and a summary of the criteria. It omits raw review text.

The collector waits up to five minutes for a pending run. If no matching
run exists, it checks human reviews immediately.
Job success and comments cannot establish approval. The artifact expires
after one day. Missing, malformed, truncated, stale or untrusted evidence
leaves CI approval unavailable. Obtain a fresh decision or an independent
human approval. An older passing run cannot substitute.

An unresolved `CHANGES_REQUESTED` review on the current head blocks both
routes only when the reviewer meets the same account and association
requirements as a human approver. PR edits and review events refresh
validation. Every push requires a fresh decision.

Both commits, all explanations and supporting evidence must be available.
Approval cannot waive required coverage, Lean proofs, consistency tests or
other merge checks.

Inspect the approval source, decision and evidence in the `proof-review`
report. Link both blocked and successful runs and their `reward-identity`
and `proof-review` artifacts in the PR. Keep generated JSON and Markdown out
of Git. Record any missing evidence, production paths not run and pending
experiments separately.

### Changes that require review

Changes to proof collection, inventory, policy enforcement, review, proof
preparation, reward validation and the validation facade require review
under `gate.<script stem>`, including `gate.proof_approval` for the approval
verifier. These modules live in `cygnus/cli/`, `proofs/tools/` and
`.github/scripts/`. The same rule covers `.github/scripts/check_support.py`.
The validation workflow uses `gate.validate_workflow`.
Changes to `.github/workflows/pr-agent.yml` (`gate.pr_agent_workflow`) or
`.pr_agent.toml` (`gate.pr_agent_config`) require human approval because
they can change how PR Agent makes its decision. These IDs apply on
introduction and removal too.

For the following inputs, prefix the repository path with `gate.` and replace
slashes with dots, as in `gate.uv.lock` or `gate.tests.conftest.py`.

- Any `conftest.py`, pytest configuration, `uv.lock`, `uv.toml` or
  `.python-version` (`gate..python-version` at the repository root)
- Any addition, edit or removal of `__init__.py` at the repository root or
  under `cygnus/`, `proofs/` or `tests/` (for example, `gate.cygnus.cli.__init__.py`).
  Python can run these files while loading the CLI, bindings, proof tools
  or tests.
- The Lean toolchain and build inputs in `proofs/` including `lean-toolchain`,
  `lake-manifest.json`, `lakefile.toml`, `lakefile.lean` and `Frontier.lean`
- The shared proof fixture in `tests/test_validate.py`, the source audit in
  `tests/test_proof_sources.py` and the proof audit
  drivers in `tests/audit/test_frontier_*.py`

Declare exact pytest node IDs, including parameter IDs. A successful pytest
exit cannot clear a missing, deselected or skipped test.

The first policy uses `policy.python.bootstrap` and `policy.lean.bootstrap`
with each target, reason and owner retained in the review report.

The job executes code from the PR head. It can flag edits to its own checks
but cannot guarantee that a modified checker still performs them. Enforce
independent review of these paths through repository rules or a trusted
workflow outside the PR head.

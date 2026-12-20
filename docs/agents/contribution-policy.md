# Contribution Policy: Git Flow, Commits, and Issue-Linked Pull Requests

Single source of truth for branch naming, commit messages, and the requirement
that every pull request references a real GitHub issue. `AGENTS.md` only
navigates here. Decided in ticket #174.

**Adoption.** The Git Flow model applies to **new branches from now on**.
Branches created before this policy keep working under their existing names
(see `grandfathered_patterns` in the policy block). No branch is renamed.

## Branch model

| Kind | Pattern | Purpose | Lifetime |
| --- | --- | --- | --- |
| `main` | `main` | Accepted, merged work. The only permanent trunk. | Permanent |
| Feature | `feature/<issue>-<slug>` or `feature/<slug>` | Development of one change. | Until merged |
| Release (experiment) | `release/<issue>-<experiment>` | **One experiment**: implementation, training runs, evaluation, and the evidence that closes it. | Until the experiment is accepted |
| Hotfix | `hotfix/<issue>-<slug>` or `hotfix/<slug>` | Urgent fix branched from `main`. | Until merged back |
| Coordinator worktree | `ticket/<n>` | Fixed per-ticket isolation created by the coordinator. | Until the ticket is integrated |
| Spec integration | `integration/<spec>` | Coordinator integration branch for one spec. | Until integrated into its release or `main` |

There is **no `develop` branch**: `main` is the only permanent trunk and
`release/*` carries the experiment-level integration fork.

`<slug>` is lowercase ASCII letters and digits with single inner `-` or `_`
separators. `<issue>` is the ticket number and is preferred whenever a ticket
exists, for example `feature/174-contribution-policy`.

### Hierarchy: how work reaches `main`

```
ticket/<n> / feature/<issue>-<slug>
        │  coordinator merges serially
        ▼
integration/<spec>            (one spec's integration line)
        │  spec integration complete
        ▼
release/<issue>-<experiment>  (one experiment: code + training + evaluation + evidence)
        │  experiment evidence accepted
        ▼
      main
```

- An experiment change follows the full chain above. The coordinator still
  owns every merge into `integration/<spec>`; see `workspace-protocol.md`.
- A non-experiment change (CI fix, documentation, small bug fix) may go from
  `feature/<issue>-<slug>` straight to `main` through its pull request.
- `hotfix/<issue>-<slug>` branches from `main` and merges back to `main` and
  to any open release that needs the fix.

### Why experiments are releases

An experiment is not done when its code merges; it is done when its training,
evaluation, and evidence exist. That lifecycle matches a release branch:

1. Branch `release/<issue>-<experiment>` for the experiment ticket.
2. Development tickets land in it through the coordinator's serialized merges.
3. Training and evaluation run from that release. Logs and final run records
   are published to **GitHub Releases**; large artifacts stay on persistent
   mounted volumes. Neither enters Git (see `document-policy.md`).
4. When the experiment evidence is accepted, merge the release into `main`.
5. A code-only pull request inside an experiment references its ticket with
   `Refs #N` or `Part of #N` and must not auto-close it.

## Commit messages and pull-request titles

Conventional Commits:

```
<type>(<scope>): <description>
```

- `type`: `feat`, `fix`, `docs`, `refactor`, `test`, `perf`, `chore`, `ci`,
  `build`, `style`, `revert`.
- `<scope>` optional, lowercase (`reward`, `health`, `proofs`, `ci`, ...).
- `<description>` may be Chinese or English; an imperative summary.
- `!` after the type or scope, or a `BREAKING CHANGE:` footer, marks a
  breaking change.
- Git-generated merge and revert subjects are accepted as-is.

**Squash merges make the pull-request title the commit that reaches `main`.**
The pull-request title follows the same rule, and CI enforces it on
`pull_request` events including `edited`. A trailing `(#NNN)` suffix is
tolerated to match existing history.

## Pull requests must reference an issue

Every pull request body must name at least one real GitHub issue:

- Closing: `Closes #N`, `Fixes #N`, `Resolves #N` — only when the ticket's
  definition of done is fully satisfied.
- Non-closing: `Refs #N`, `Part of #N`, `Refs owner/repo#N`.

A bare `#N` with no keyword does not count. The number must resolve to an
**issue**, not to another pull request: GitHub shares one number space across
both, so CI resolves each reference through the API and rejects references
that are pull requests or do not exist. The check re-runs on `edited`, so
adding and then deleting a reference does not bypass it.

Strictness depends on the **base branch**:

| Base | Requirement |
| --- | --- |
| `main` | At least one closing reference, or an explicit `Part of #N`. `Refs #N` alone is not enough. |
| `release/<issue>-<experiment>` | Must not close the release's own experiment ticket (`Closes #<issue>` is rejected). Use `Refs #N` / `Part of #N` until the evidence is accepted. Other tickets may be closed. |
| anything else | At least one resolvable issue reference. |

## Agent rule: the issue comes first

Users may forget to create the ticket. Before opening a pull request an agent
must confirm that the corresponding issue exists; if it does not, create it
first and then reference it. Prefer creating the issue as soon as the
requirement is clear from the conversation, then implement, then open the PR.

## Enforcement layers

| Layer | What it checks | Bypass | Backstop |
| --- | --- | --- | --- |
| Local `commit-msg` hook | Commit subject format | `--no-verify`, uninstalled hooks, GUI clients | PR title check in CI |
| Local `pre-push` hook | Pushed branch name | Same as above | Branch-name check in CI |
| `scripts/validate.py --check contribution-policy` | Policy block parses; its own examples satisfy its rules | Editing the policy | Required check in CI |
| PR workflow `.github/workflows/contribution.yml` | Branch name, PR title, issue references with base-branch strictness | None once required | GitHub branch protection |
| GitHub rulesets / branch protection | Required checks, optional branch-creation naming restrictions | Maintainer settings | Maintainer settings |

Local hooks give fast feedback only; they are not the enforcement boundary.
The only local override is Git's native `--no-verify`; there is no separate
skip flag. After this lands, mark the `contribution-policy` job as a required
status check on `main`. GitHub rulesets can additionally restrict branch
creation to the patterns above; that is a maintainer action and is **not**
performed by this change.

### Installing the local hooks

```bash
bash scripts/install_git_hooks.sh
```

Sets `core.hooksPath` to `.githooks` for this repository only and installs no
external dependency. Run once per clone; linked worktrees share the setting.
The hooks need `python3` on `PATH` and call the same
`scripts/contribution_policy.py` module that CI uses.

## Machine-readable policy

The hooks, the facade check, and the CI workflow all read this block. Editing
a rule means editing it here.

```json contribution-policy
{
  "version": 1,
  "commit": {
    "types": ["feat", "fix", "docs", "refactor", "test", "perf", "chore", "ci", "build", "style", "revert"],
    "description": "Conventional Commits subject; scope optional; Chinese or English description; optional (#NNN) suffix; PR titles follow the same rule",
    "examples": ["feat(reward): 双峰奖励——把置信度训练成判定型", "ci: gate contribution policy on pull requests"],
    "merge_subject_prefixes": ["Merge ", "Revert \""]
  },
  "branches": {
    "permanent": ["main"],
    "prefixes": ["feature", "release", "hotfix"],
    "coordinator_patterns": ["^ticket/[0-9]+$", "^integration/[A-Za-z0-9._-]+$"],
    "grandfathered_patterns": ["^worktree-[a-z-]+$", "^docs/[A-Za-z0-9._/-]+$", "^review/[A-Za-z0-9._/-]+$", "^feat/[A-Za-z0-9._/-]+$", "^recovered/[A-Za-z0-9._/-]+$", "^recovery/[A-Za-z0-9._/-]+$"],
    "slug_pattern": "^[a-z0-9]+(?:[-_][a-z0-9]+)*$",
    "examples": ["feature/174-contribution-policy", "release/125-bimodal-reward", "hotfix/173-ci-gate"]
  },
  "pull_request": {
    "closing_keywords": ["closes", "close", "closed", "fixes", "fix", "fixed", "resolves", "resolve", "resolved"],
    "reference_keywords": ["refs", "references", "part of"],
    "body_required": true,
    "title_follows_commit_policy": true,
    "main_requires": "closing or part-of reference",
    "release_base_forbids_closing_own_experiment": true
  }
}
```

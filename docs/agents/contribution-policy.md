# Contribution Policy: Git Flow, Commits, and Issue-Linked Pull Requests

Single source of truth for branch naming, commit messages, and the requirement
that every pull request references a real GitHub issue. `AGENTS.md` only
navigates here. Decided in ticket #174.

**Adoption.** Standard Git Flow applies to **new branches from now on**. The
older coordinator-specific names (`ticket/<n>`, `integration/<spec>`) are
retired: new work uses `feature/*` and `develop`. Branches created before this
policy keep working under their existing names (see `grandfathered_patterns`).
No existing branch is renamed by this policy.

## Branch model

Two long-lived branches, plus short-lived topic branches:

| Kind | Pattern | Branches from | Merges into | Purpose |
| --- | --- | --- | --- | --- |
| `main` | `main` | — | — | Accepted, released work. Only `release/*` and `hotfix/*` merge here. |
| `develop` | `develop` | — | `release/*`, `main` | Integration line for all development. |
| Feature | `feature/<issue>-<slug>` or `feature/<slug>` | `develop` | `develop` | One change. |
| Release (experiment) | `release/<issue>-<experiment>` | `develop` | `main` **and** back to `develop` | One experiment: implementation, training, evaluation, evidence. |
| Hotfix | `hotfix/<issue>-<slug>` or `hotfix/<slug>` | `main` | `main` **and** back to `develop` | Urgent fix. |

There is no `ticket/<n>` or `integration/<spec>` in the new model. The
coordinator creates per-ticket worktrees on **`feature/<issue>-<slug>`**
branches and merges serially into **`develop`** (see `workspace-protocol.md`).

`<slug>` is lowercase ASCII letters and digits with single inner `-` or `_`
separators. `<issue>` is the ticket number, preferred whenever a ticket exists,
for example `feature/174-contribution-policy`.

### Hierarchy

```
feature/<issue>-<slug>  ──┐
                          │  coordinator merges serially
                          ▼
                       develop ────────────────┐
                          │                    │
              release/<issue>-<experiment>     │  (cut from develop)
                          │                    │
              experiment evidence accepted     │
                          │                    │
                          ▼                    │
                        main ◄──────────────────┘  (release merges back to develop)

hotfix/<issue>-<slug>: main → fix → main + develop
```

- Development: `feature/*` → `develop`.
- An experiment: cut `release/<issue>-<experiment>` from `develop`, run its
  training, evaluation, and evidence there. When accepted, merge the release
  into `main` **and** back into `develop`.
- A hotfix: branch from `main`, merge to `main` and back to `develop`.
- Only `release/*` and `hotfix/*` ever target `main`. A `feature/*` pull
  request targets `develop`.

### Why experiments are releases

An experiment is not done when its code merges; it is done when its training,
evaluation, and evidence exist. That lifecycle matches a release branch:

1. Cut `release/<issue>-<experiment>` from `develop` for the experiment ticket.
2. Development features land in `develop`; the release carries the experiment.
3. Training and evaluation run from that release. Logs and final run records
   are published to **GitHub Releases**; large artifacts stay on persistent
   mounted volumes. Neither enters Git (see `document-policy.md`).
4. When the experiment evidence is accepted, merge the release into `main` and
   back into `develop`.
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

**Squash merges make the pull-request title the commit that reaches the base
branch.** The pull-request title follows the same rule, enforced on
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
that are pull requests or do not exist. The check re-runs on `edited`.

Strictness depends on the **base branch**:

| Base | Branch-source rule | Issue-reference rule |
| --- | --- | --- |
| `main` | Head must be `release/*` or `hotfix/*`. | At least one closing reference or explicit `Part of #N`. `Refs #N` alone is not enough. |
| `develop` | Head must be `feature/*`, `release/*`, or `hotfix/*`. | At least one closing reference or explicit `Part of #N`. |
| `release/<issue>-<experiment>` | Any. | Must not close the release's own experiment ticket (`Closes #<issue>` is rejected). Use `Refs #N` / `Part of #N`. |
| anything else | Any. | At least one resolvable issue reference. |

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
status check on `main` and `develop`. GitHub rulesets can additionally restrict
branch creation to the patterns above; that is a maintainer action and is
**not** performed by this change.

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
  "version": 2,
  "commit": {
    "types": ["feat", "fix", "docs", "refactor", "test", "perf", "chore", "ci", "build", "style", "revert"],
    "description": "Conventional Commits subject; scope optional; Chinese or English description; optional (#NNN) suffix; PR titles follow the same rule",
    "examples": ["feat(reward): 双峰奖励——把置信度训练成判定型", "ci: gate contribution policy on pull requests"],
    "merge_subject_prefixes": ["Merge ", "Revert \""]
  },
  "branches": {
    "permanent": ["main", "develop"],
    "prefixes": ["feature", "release", "hotfix"],
    "coordinator_patterns": [],
    "grandfathered_patterns": ["^worktree-[a-z-]+$", "^docs/[A-Za-z0-9._/-]+$", "^review/[A-Za-z0-9._/-]+$", "^feat/[A-Za-z0-9._/-]+$", "^recovered/[A-Za-z0-9._/-]+$", "^recovery/[A-Za-z0-9._/-]+$", "^ticket/[0-9]+$", "^integration/[A-Za-z0-9._/-]+$"],
    "slug_pattern": "^[a-z0-9]+(?:[-_][a-z0-9]+)*$",
    "examples": ["feature/174-contribution-policy", "release/125-bimodal-reward", "hotfix/173-ci-gate"]
  },
  "pull_request": {
    "closing_keywords": ["closes", "close", "closed", "fixes", "fix", "fixed", "resolves", "resolve", "resolved"],
    "reference_keywords": ["refs", "references", "part of"],
    "body_required": true,
    "title_follows_commit_policy": true,
    "main_head_prefixes": ["release", "hotfix"],
    "develop_head_prefixes": ["feature", "release", "hotfix"],
    "main_requires": "closing or part-of reference",
    "develop_requires": "closing or part-of reference",
    "release_base_forbids_closing_own_experiment": true
  }
}
```

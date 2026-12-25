# Contribution Policy: Git Flow, Commits, and Issue-Linked Pull Requests

The fenced JSON block below is the machine-readable policy for branch naming,
commit messages, and issue-linked pull requests; editing a rule means editing
that block.

## Branch model

```
feature/<issue>-<slug>  ──┐
                          │  coordinator merges serially
                          ▼
                       develop ────────────────┐
                          │                    │
              release/<issue>-<experiment>     │  (cut from develop)
                          │                    │
              experiment evidence accepted     │
                          ▼                    │
                        main ◄──────────────────┘  (release merges back to develop)

hotfix/<issue>-<slug>: main → fix → main + develop
```

### Why experiments are releases

An experiment is not done when its code merges; it is done when its training,
evaluation, and evidence exist. That lifecycle matches a release branch:

1. Cut `release/<issue>-<experiment>` from `develop` for the experiment ticket.
2. Training and evaluation run from that release. Logs and final run records
   are published to **GitHub Releases**; large artifacts stay on persistent
   mounted volumes. Neither enters Git (see `document-policy.md`).
3. When the experiment evidence is accepted, merge the release into `main` and
   back into `develop`.
4. A code-only pull request inside an experiment references its ticket with
   `Refs #N` or `Part of #N` and must not auto-close it.

## Local hooks

Run once per clone: `bash scripts/install_git_hooks.sh`. Local hooks give fast
feedback only; the `contribution-policy` workflow is the enforcement boundary.

## Machine-readable policy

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

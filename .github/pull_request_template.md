## Completion states

Mark each state explicitly with its evidence; the definitions live in
`docs/agents/completion-protocol.md`.

- [ ] **Local implementation complete** — branch, commit SHA, targeted checks run and results, unresolved failures.
- [ ] **Integration complete** — merged into the integration branch; `merge` scope results.
- [ ] **Runtime validation complete** — production entry point executed and runtime effect observed (state the evidence, or state that it was not run).
- [ ] **Spec complete** — every acceptance criterion has its required evidence, including any specified experiment evidence.

## Actual check scope

Which checks ran, with which command and scope (for example
`uv run python .github/scripts/validate.py --scope full`):

<!-- write the commands and results; do not leave blank -->

## Checks not run

<!-- write `none` explicitly, or list each check not run and why; blank or omitted is not "none" -->

## Production paths not validated

<!-- write `none` explicitly, or list each production path not validated; blank or omitted is not "none" -->

## Experiment prerelease

<!-- If no server run is involved, write "none". Feature PRs may plan experiments
but cannot submit them. For a release PR, record the experiment issue, the
release/<x.y.z> branch and full SHA from uv run poe check-experiment-release,
then add the server run ID and evidence before merging into main. -->

## Pending experiments

<!-- write `none` explicitly, or list pending experiments; blank or omitted is not "none" -->

## Remaining tickets

<!-- write `none` explicitly, or list remaining tickets; blank or omitted is not "none" -->

## Requirement-to-runtime trace

Record the trace for each core functional definition-of-done requirement; see
`docs/agents/requirement-to-runtime-trace.md`.

## Linked issue

Every pull request must link a real GitHub issue; `git-flow` CI enforces the
issue link and Sagittarius base-branch rules (`docs/agents/git-flow.md`).
Write `Closes #N` (or the full issue URL) on a visible line **outside HTML
comments**. Use `Refs <full issue URL>` for `main` → `develop` sync PRs and
for experiment tickets that must stay open.

<!-- Put the issue reference below this line, outside any HTML comment. -->

## Proof coverage and review

<!-- State domain, assumptions, mapping and stable relation IDs, or explain why unchanged.
For each changed ID from proof-review.md include a line outside this comment.
Proof-review: id1,id2 | rationale | https://github.com/owner/repo/actions/runs/123
Link blocked and passing runs and both artifacts (reward-identity and proof-review).
For reported changes, check proof-review after each push for human or CI approval of the current head.
CI requires verified PR Agent input for this repository, PR and commit. It requires an empty
key_issues_to_review array, security_concerns=No, relevant_tests=Yes and risk_level=low or medium.
The proceed flag only controls automatic deep review, which still requires low risk.
Human approvals and change requests count only from a non-author GitHub User whose
review lists OWNER, MEMBER or COLLABORATOR as the author_association.
Job success and comments cannot establish approval. Changes to the PR Agent workflow or
configuration need human approval. Resolve outstanding change requests. All other checks still apply.
See docs/agents/workspace-protocol.md. Record outstanding runtime or experimental evidence above. -->

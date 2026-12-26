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

Every pull request must reference a real GitHub issue; CI enforces the
base-branch rules in `docs/agents/git-flow.md`.

Linked issue: <!-- e.g. Closes #174 -->

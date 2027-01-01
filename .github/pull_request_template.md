## Actual checks

Which checks ran, with which command and scope (for example
`uv run python .github/scripts/validate.py --scope full`):

<!-- write the commands and results; do not leave blank -->

## Checks not run

<!-- write `none` explicitly, or list each check not run and why; blank or omitted is not "none" -->

## Production paths not validated

<!-- write `none` explicitly, or list each production path not validated; blank or omitted is not "none" -->

## Experiment prerelease

<!-- If no server run is involved, write "none". Server runs are submitted only
from a clean semver release/<x.y.z> branch. Record the output of
`uv run poe check-experiment-release` (branch and full SHA), the experiment issue,
and the server run ID and evidence. -->

## Pending experiments

<!-- write `none` explicitly, or list pending experiments; blank or omitted is not "none" -->

## Remaining tickets

<!-- write `none` explicitly, or list remaining tickets; blank or omitted is not "none" -->

## Requirement-to-runtime trace

Record the production entry point, call chain and observable effect for each core
functional requirement; see `docs/agents/requirement-to-runtime-trace.md`.

## Linked issue

Every pull request must link a real GitHub issue on a visible line **outside HTML
comments** (`Closes #N` for completed code tickets; use `Refs <full issue URL>` to
keep an experiment ticket open until its evidence exists). Branch, commit-message
and issue-link rules are checked by CI.

<!-- Put the issue reference below this line, outside any HTML comment. -->

## Claim, relation, and reward identity evidence

<!-- For gradient-policy claims, state claim IDs, mathematical domain and
assumptions, Lean theorem or counterexample names, and status (proved / refuted /
hypothesis / empirical) per docs/agents/gradient-policy-formalization.md.
For proof binding or relation changes, list the stable relation IDs, parameter
mapping and the `@check` decorator bindings (`module`/`theorem`) they change,
plus the exact consistency test node IDs. Link or cite the `proof` check result
and the `reward-identity` artifact (reports/reward-identity.json and .md
summary), or write "unchanged" when unaffected. Skipped or missing tests are not
passing evidence. -->

## Completion states

Mark each state explicitly with its evidence. These states are independent:
one does not imply another. See `docs/agents/completion-protocol.md`.

- [ ] **Local implementation complete** — branch, commit SHA, targeted checks run and results, unresolved failures.
- [ ] **Integration complete** — merged into the integration branch; `merge` scope results.
- [ ] **Runtime validation complete** — production entry point executed and runtime effect observed (state the evidence, or state that it was not run).
- [ ] **Spec complete** — every acceptance criterion has its required evidence, including any specified experiment evidence.

> Ready for review means only that the implementation is ready for review. It
> does not mean runtime validation is complete and it does not mean spec completion.

## Actual check scope

Which checks ran, with which command and scope (for example
`uv run python scripts/validate.py --scope full`):

<!-- write the commands and results; do not leave blank -->

## Checks not run

<!-- write `none` explicitly, or list each check not run and why; blank or omitted is not "none" -->

## Production paths not validated

<!-- write `none` explicitly, or list each production path not validated; blank or omitted is not "none" -->

## Pending experiments

<!-- write `none` explicitly, or list pending experiments; blank or omitted is not "none" -->

## Remaining tickets

<!-- write `none` explicitly, or list remaining tickets; blank or omitted is not "none" -->

## Requirement-to-runtime trace

For each core functional definition-of-done requirement, record the production
entry point, the call chain to the runtime effect, and the corresponding test.
A component whose only callers are tests cannot count as runtime complete. See
`docs/agents/requirement-to-runtime-trace.md` and the `requirement-trace` check
in `scripts/validate.py`.

## Linked issue

Every pull request must reference a real GitHub issue; CI rejects a missing
reference, a reference that resolves to another pull request, or one that
violates the base-branch rules in `docs/agents/contribution-policy.md`.

- Base `main`: head must be `release/*` or `hotfix/*`; use `Closes #N` (ticket
  complete) or `Part of #N` (explicit continuation); `Refs #N` alone is not
  enough.
- Base `develop`: head must be `feature/*`, `release/*`, or `hotfix/*`; same
  closing-or-Part-of rule.
- Base `release/<issue>-...`: do not close that release's own experiment
  ticket; use `Refs #N` / `Part of #N`.

Linked issue: <!-- e.g. Closes #174 -->

## Closing conditions

- **Code ticket**: use a closing keyword (`Closes #N`, `Fixes #N`) only when
  the ticket definition of done is fully satisfied.
- **Real experiment ticket**: remains open until its specified experiment
  evidence exists. A code-only pull request must not auto-close it; reference
  it with `Refs #N` or `Part of #N` and do not use a closing keyword.

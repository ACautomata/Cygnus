# Completion and Review Protocol

Single source of truth for how a pull request and its completion report state
what is actually done. The pull-request template
(`.github/pull_request_template.md`) asks for these fields; this page defines
their meaning. Always-loaded agent instructions (`AGENTS.md`) only point here.

## Four completion states

Each state has its own evidence requirements. One state never implies another.

| State | Meaning | Evidence required |
| --- | --- | --- |
| Local implementation complete | The change exists on the ticket branch and its targeted checks pass. | Branch and commit SHA, targeted checks run and their results, unresolved failures. |
| Integration complete | The change is merged into the integration branch and the affected and shared contract checks pass. | Merge commit, `merge` scope results. |
| Runtime validation complete | The production entry point was executed and the runtime effect was observed. | Production entry point, call chain, runtime evidence (or an explicit statement that it was not run). |
| Spec complete | Every acceptance criterion of the spec has its required evidence, including any specified experiment evidence. | Per-criterion evidence, including experiment results where the spec requires them. |

## Ready for review

A ready-for-review pull request means only that the implementation is ready
for review. It does not mean runtime validation is complete and it does not
mean the spec is complete.

## Completion reports

A completion report enumerates, explicitly:

- the actual check scope (which checks ran, with which command),
- checks not run,
- production paths not validated,
- pending experiments,
- remaining tickets.

Blank or omitted fields are not equivalent to "none". Write `none` or state
what is missing; a blank field is treated as unknown, not as complete.

## Requirement-to-runtime trace

Integration review records the requirement-to-runtime trace defined in
`docs/agents/requirement-to-runtime-trace.md`.

## Closing conditions

Closing conditions differ by ticket type:

- **Code ticket**: may be closed when its definition of done is satisfied:
  implementation complete, integration complete, required checks passing, and
  the requirement-to-runtime trace recorded for core functional requirements.
  Use a closing keyword such as `Closes #N` or `Fixes #N` in visible PR body text
  (outside HTML comments) only for a code ticket whose definition of done is fully
  satisfied; PRs merged into `develop` are also closed by Sagittarius's branch
  lifecycle workflow when its `Closes #N` rule fires.
- **Real experiment ticket**: remains open until its specified experiment
  evidence exists. A code-only pull request must not auto-close it, even when
  all code and tests pass. Reference it with `Refs #N`, `Part of #N` or
  `Refs <full issue URL>` and do not use an auto-closing keyword.

## Related protocols

- Pull-request template: `.github/pull_request_template.md`.
- Requirement-to-runtime trace: `docs/agents/requirement-to-runtime-trace.md`.
- Workspace, merge, and validation protocol: `docs/agents/workspace-protocol.md`.
- Git Flow, commit and merge rules (owned by Sagittarius): `docs/agents/git-flow.md`.

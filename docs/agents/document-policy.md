# Document Policy

This policy says which documents belong in the tracked repository tree, by
audience and lifetime, and which content must stay outside Git.

## Out-of-tree content

The following content is transient or evidence-producing and must not be added
to the tracked document tree:

- Transient exploration and scratch notes: keep them outside the repository.
- Coordination notes and ticket handoffs: live in GitHub issues, pull requests,
  and their comments, not in `docs/`.
- Per-spec implementation reports: live in pull request descriptions and issue
  comments, not in `docs/`.
- Experiment logs and final run records: publish them to **GitHub Releases**.
- Large artifacts (checkpoints, samples, datasets): keep them on **persistent
  mounted volumes**. They are never committed to Git.
- Generated validation reports (`reports/reward-identity.json` and `.md`), Lean
  build outputs (`.lake/`) and temporary axiom probes: keep them out of Git; CI
  publishes proof evidence through the `reward-identity` artifact.

## Placement reference

Keep Cygnus-specific agent guidance in `AGENTS.md`, `REVIEW.md` and `docs/agents/`.
`docs/agents/` holds only Cygnus formalization rules, the requirement-to-runtime
trace, and this policy — do not add generic branch, triage, label, bootstrap, or
review-workflow prose that duplicates the tools or plugins owning those rules.
Store architecture decisions under `docs/adr/` (superseded decisions are marked
with a dated note rather than rewritten). Research conclusions and paper notes
all belong in the unified research wiki under `docs/wiki/`, navigated from
`docs/wiki/index.md`: research conclusions under `docs/wiki/research/`, paper
notes in topic folders such as `docs/wiki/rlcr/` and `docs/wiki/related/`, and
recipes such as `docs/wiki/two-arm-recipes.md`. Research documents about proofs
(for example measurability tables) also live in `docs/wiki/research/`, never in
a separate `proofs/docs/` tree. Keep `docs/agents/` and `docs/adr/` boundaries
unchanged. Keep Lean modules, proof package references (`proofs/README.md`)
and TeX derivations with `proofs/`. Place executable rules in configuration
files alongside the tools that consume them.

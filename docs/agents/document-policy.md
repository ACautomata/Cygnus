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

## Placement reference

Keep agent guidance in `AGENTS.md`, `REVIEW.md` and `docs/agents/`. Store architecture
decisions under `docs/adr/`, research conclusions under `docs/research/` and paper
notes under `docs/wiki/`. Keep proof references and TeX with `proofs/`. Place
executable rules in configuration files alongside the tools that consume them.

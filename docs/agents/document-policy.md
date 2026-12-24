# Document Policy

This policy says which documents belong in the tracked repository tree, by
audience and lifetime, and which content must stay outside Git. The
machine-readable block at the end of this file is the single source of truth
read by the `doc-layout` check in `scripts/validate.py`, which runs locally
and in CI. Adding a document category means editing that block here; placing a
file in a new directory does not admit it.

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

The `doc-layout` check rejects transient content by path pattern and by heading
marker (see `transient` in the block), even when the file sits inside an
otherwise admitted directory.

## Machine-readable policy

```json doc-layout-policy
{
  "version": 1,
  "document_extensions": [".md", ".tex"],
  "checked_roots": ["docs/"],
  "categories": [
    {
      "id": "agent-navigation",
      "audience": "agents and maintainers",
      "lifetime": "durable; consulted every session or whenever an agent works in the repo",
      "paths": [
        "AGENTS.md",
        "README.md",
        "GLOSSARY.md",
        "docs/agents/**",
        ".claude/skills/**",
        ".github/pull_request_template.md"
      ],
      "admission": "navigation pointers to operative rules, shared domain vocabulary, and agent procedures; no status or task history"
    },
    {
      "id": "adr",
      "audience": "maintainers and agents",
      "lifetime": "durable; superseded rather than deleted",
      "paths": ["docs/adr/**"],
      "admission": "one architectural decision with context, considered options, and consequences"
    },
    {
      "id": "research",
      "audience": "researchers",
      "lifetime": "durable research conclusion",
      "paths": ["docs/research/**"],
      "admission": "conclusions, audits, source fact checks, and proof boundaries useful beyond the producing spec; not per-spec implementation reports, raw logs, or run results"
    },
    {
      "id": "paper-wiki",
      "audience": "researchers",
      "lifetime": "durable reference material",
      "paths": ["docs/wiki/**"],
      "admission": "structured paper or upstream-source reference material with provenance"
    },
    {
      "id": "operational-recipes",
      "audience": "operators and maintainers",
      "lifetime": "durable operational procedure",
      "paths": ["docs/two-arm-recipes.md", "patches/*/README.md"],
      "admission": "repeatable commands, configuration, and patch instructions; no run results or experiment logs"
    },
    {
      "id": "proof-package",
      "audience": "proof maintainers",
      "lifetime": "durable proof documentation",
      "paths": ["proofs/README.md", "proofs/docs/**", "proofs/tex/**"],
      "admission": "theorem-package overview, proof boundaries, measurability notes, and TeX writeups"
    }
  ],
  "transient": {
    "path_patterns": [
      "**/*handoff*",
      "**/*coordination*",
      "**/*implementation-report*",
      "**/*implementation_report*",
      "**/*experiment-log*",
      "**/*experiment_log*",
      "**/*run-log*",
      "**/*run_log*",
      "**/*progress-report*",
      "**/*status-report*",
      "**/*.log",
      "docs/**/scratch/**",
      "docs/**/notes/**",
      "docs/**/runs/**",
      "docs/**/tickets/**"
    ],
    "heading_markers": [
      "implementation report",
      "ticket handoff",
      "coordination notes",
      "experiment log",
      "run log",
      "progress report",
      "status report"
    ]
  },
  "out_of_tree": {
    "transient_exploration": "scratch notes outside the repository; never committed",
    "coordination_and_handoffs": "GitHub issues, pull requests, and their comments",
    "per_spec_implementation_reports": "pull request descriptions and issue comments; not docs/",
    "experiment_logs": "GitHub Releases",
    "final_run_records": "GitHub Releases",
    "large_artifacts": "persistent mounted volumes for checkpoints, samples, and datasets; never Git"
  }
}
```

# Document Policy

This policy says which documents belong in the tracked repository tree, by
audience and lifetime, and which content must stay outside Git. It is enforced
mechanically by the `doc-layout` check in `scripts/validate.py`, which runs
locally and in CI with the same command:

```bash
uv run python scripts/validate.py --scope full --check doc-layout
```

The machine-readable block at the end of this file is the single source of
truth the check reads. Adding a document category means editing that block
here; placing a file in a new directory does not admit it.

## Categories

| Category | Audience | Lifetime | Admission criteria |
| --- | --- | --- | --- |
| `agent-navigation` | Agents and maintainers | Durable; consulted every session or whenever an agent works in the repo | Navigation pointers to operative rules, shared domain vocabulary, and agent procedures. Must not duplicate procedures whose source of truth lives elsewhere, and must not carry status or task history. |
| `adr` | Maintainers and agents | Durable; superseded rather than deleted | One architectural decision with context, considered options, and consequences, recorded under `docs/adr/`. |
| `research` | Researchers | Durable research conclusion | Conclusions, audits, source fact checks, and proof boundaries that remain useful after the spec that produced them. Must state scope and evidence limits. Not a per-spec implementation report, not raw logs, not run results. |
| `paper-wiki` | Researchers | Durable reference material | Structured paper or upstream-source reference material with provenance, under `docs/wiki/`. |
| `operational-recipes` | Operators and maintainers | Durable operational procedure | Repeatable commands, configuration, and patch instructions for running experiments or applying patches. Must not contain run results or experiment logs. |
| `proof-package` | Proof maintainers | Durable proof documentation | Theorem-package overview, proof boundaries, measurability notes, and TeX writeups under `proofs/`. |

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
  mounted volumes**. They are never committed to Git, and the document check
  does not require or permit committing them.

The `doc-layout` check rejects transient content by path pattern (for example
handoff, coordination, implementation-report, experiment-log, run-log, scratch,
notes, runs, tickets, and `*.log`) and by heading marker (for example an
`Implementation Report` or `Ticket Handoff` heading), even when the file sits
inside an otherwise admitted directory.

## Existing documents

Existing durable documents are kept; this policy does not delete historical
research to shrink the tree. Every tracked document is classified as follows:

| Path | Category | Rationale |
| --- | --- | --- |
| `AGENTS.md`, `README.md`, `GLOSSARY.md` | `agent-navigation` | Repository entry point, always-loaded navigation, and shared domain vocabulary. |
| `docs/agents/**` (including this policy) | `agent-navigation` | Navigation pointers and agent operating rules. |
| `.claude/skills/**` | `agent-navigation` | Durable agent procedures and feature map. |
| `.github/pull_request_template.md` | `agent-navigation` | Durable pull-request completion checklist for authors and reviewers, pointing to the completion protocol and requirement-to-runtime trace. |
| `docs/adr/**` | `adr` | Architectural decision records. |
| `docs/research/**` | `research` | Durable research conclusions and source audits (see below). |
| `docs/wiki/**` | `paper-wiki` | RLCR paper wiki pages and their extracted data. |
| `docs/two-arm-recipes.md` | `operational-recipes` | Repeatable two-arm experiment recipe. |
| `patches/*/README.md` | `operational-recipes` | Patch application instructions. |
| `proofs/README.md`, `proofs/docs/**`, `proofs/tex/**` | `proof-package` | Proof-package overview, measurability notes, and TeX writeups. |

### Inspection of `docs/research/**` and `docs/wiki/**`

- `docs/research/rlcr-upstream-metric-alignment.md` — durable source alignment
  audit against a pinned upstream revision. Keep as `research`.
- `docs/research/spec-125-final-report.md` — **durable research conclusion**,
  not a per-spec implementation report. It records the spec #125 audit
  conclusions (preferred direction, Lean/exact-arithmetic findings, evidence
  boundaries, and reproduction commands), which remain the reference for later
  estimator work. It does not enumerate changed files or hand off work. Keep as
  `research`.
- `docs/research/t10-health-diagnosis-20261211.md` — durable diagnosis of a
  fixed run plus experiment design and protocol facts. Keep as `research`.
- `docs/research/t2-joint-policy.md` — durable proof and counterexample
  conclusions with explicit boundaries. Keep as `research`.
- `docs/research/verl-off-policy-correction.md` and
  `docs/research/verl-server-facts.md` — durable upstream and server source
  facts. Keep as `research`.
- `docs/wiki/rlcr/**` — durable paper reference pages, including
  `12-verification-report.md` (claim verification against pinned sources) and
  `data/*.json` (extracted tables and prototype results). Keep as
  `paper-wiki`.

No existing tracked document is demonstrably transient, so no existing document
was migrated or removed by this policy. If a future inspection finds a
demonstrably transient document, record its source path and destination
(GitHub Release, issue/PR, or persistent volume) here before removing it.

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

# Cygnus feature map

One file per user-facing offline feature. Each file states what the feature is, how a user reaches it, the exact harness commands, and the observable end state that proves it works.

This map covers the surfaces a researcher or agent can drive from a checkout. Training runs (`scripts/launch_*.sh`, `configs/verl/*.yaml`) need the DCU cluster and are out of scope — see the `openbayes-server` skill for those.

| Feature | Entry point | Needs |
| --- | --- | --- |
| [Score rollouts](scoring-rollouts.md) | `python -m cygnus.cli` | rollouts JSONL + scripted scorer JSON |
| [Audit a saved health step](health-audit.md) | `scripts/audit_health.py` | run dir with `health_metrics.jsonl` (and `health_rollouts.jsonl` for full reconciliation) |
| [Compose a health evidence report](health-evidence-report.md) | `scripts/report_health_evidence.py` | saved health artifacts |

Fixtures for all three come from `make-fixtures.sh` in the skill root.

Missing preconditions are recorded per feature under Gotchas rather than papered over by a weaker journey. The two notable ones: full health reconciliation (status `matched`) and the paired cluster bootstrap need per-sample audit JSONL that only a real training run writes; the offline fixtures prove only the aggregate-only and insufficient-evidence paths.

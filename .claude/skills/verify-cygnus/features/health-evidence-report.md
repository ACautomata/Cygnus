# Compose a health evidence report

Builds the offline evidence document for a health comparison: a JSON row plus a readable text report. With full per-sample audits it adds the question-cluster paired bootstrap; with only historical aggregates it must return `insufficient_evidence` and must not manufacture intervals.

## Sub-features

- Historical aggregate input (`--history-aggregate <health_metrics.jsonl>`): reads the saved rows only, reports the fixed AUROC criterion as historical facts, and returns `status: insufficient_evidence` with the unavailable analyses listed and `"bootstrap": null`.
- Full paired input (`--before-audit` / `--after-audit` / `--train-questions`): computes the paired cluster bootstrap and the deduplicated (train-overlap) view.
- Outputs: `--output-json <file>` (machine row), `--output-report <file>` (text), or stdout when neither is given.
- Strict gate: `--strict-evidence` exits 3 when the report status is not `complete`, while still writing the report.

## How to get to it (user POV)

```sh
uv run python scripts/report_health_evidence.py --history-aggregate <health_metrics.jsonl> \
    --output-json <evidence.json> --output-report <evidence.txt>
```

Every input is a saved artifact path. The command never starts generation, loads a checkpoint, or contacts training.

## Driving it with `uv run python`

```sh
sh .claude/skills/verify-cygnus/make-fixtures.sh <scratch>
uv run python scripts/report_health_evidence.py --history-aggregate <scratch>/health_metrics.jsonl \
    --output-json <scratch>/evidence.json --output-report <scratch>/evidence.txt
```

Expected end state: exit code 0; `evidence.json` has `"status": "insufficient_evidence"`, `"analysis": "aggregate_only_no_per_sample_analysis"`, `"before": null`, `"after": null`, `"bootstrap": null`, and an `unavailable_analyses` list containing `per_sample`, `confidence_distributions`, `ties`, `paired`, `question_cluster_bootstrap`, and `length_format_parse_finish_buckets`; `"interval_fallback"` is `"not_permitted"`. `evidence.txt` contains `status: insufficient_evidence`, both historical lines (`step 0 AUROC=0.5497600`, `step 10 AUROC=0.5893516`), and the line `No independent-rollout interval fallback was used.` The JSON must contain no interval, lower/upper bound, or synthesized distribution.

Strict gate (stdout only):

```sh
uv run python scripts/report_health_evidence.py --history-aggregate <scratch>/health_metrics.jsonl --strict-evidence
```

Expected: exit code 3, and the full `insufficient_evidence` row still printed on stdout. Exit 3 means "report written, evidence not complete" — capture both the code and the row.

Seeded reproducibility of the bootstrap settings echo:

```sh
uv run python scripts/report_health_evidence.py --history-aggregate <scratch>/health_metrics.jsonl \
    --seed 7 --resamples 200 --output-json <scratch>/evidence-seed7.json
```

Expected: `configuration.bootstrap` echoes `{"confidence_level": 0.95, "resample_count": 200, "seed": 7}`; with aggregate-only input the bootstrap itself stays `null`.

## Gotchas

- This command's strict exit code is 3; `scripts/audit_health.py`'s is 2. Both are correct. Do not align them "for consistency" — check the intent before changing either.
- The complete paired-bootstrap path needs per-sample audit JSONL for two checkpoints plus the train-questions file. No offline fixture in this skill produces those; a journey for it must report the missing precondition instead of passing on aggregate-only data.
- `--history-aggregate` rows only need `{"step": ..., "data": {...}}`; the AUROC value shown is the saved one, never recomputed, so it proves the renderer, not the metric.
- Written output files are plain text/JSON in the path you gave; if the path's parent directory does not exist the command exits 2 with a `status: error` envelope on stderr.

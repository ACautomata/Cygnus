# Audit a saved health step

Reconciles one saved health step: it recomputes the reward and calibration metrics from the per-sample audit rows and compares them with the originally saved aggregate. When the run predates per-sample audit (or the audit file is gone), it must say so explicitly instead of inventing per-sample statistics.

## Sub-features

- `matched`: saved `health_rollouts.jsonl` and `health_metrics.jsonl` agree within `--tolerance` (default `1e-12`); the JSON row carries `"status": "matched"`, the recomputed metrics, and empty `differences`.
- `insufficient_evidence`: aggregate rows exist but no per-sample audit does. The row lists `unavailable_analyses` (`per_sample`, `ties`, `paired`, `cluster`) and `record_count: 0`; exit code 0 by default.
- Strict gate: `--strict-evidence` turns the aggregate-only state into a non-zero exit so a pipeline can refuse it.
- Attempt selection: `--attempt-id` pins a retry; without it the latest complete aggregate attempt is selected and older ones are reported in `discarded_attempts`.

## How to get to it (user POV)

```sh
uv run python scripts/audit_health.py --run-dir <run-dir> --step <step>
```

`<run-dir>` is a directory of saved artifacts; the command defaults the two input paths to `<run-dir>/health_rollouts.jsonl` and `<run-dir>/health_metrics.jsonl`, or takes explicit `--audit` / `--metrics`. It prints exactly one JSON object on stdout and never starts generation or loads a checkpoint.

## Driving it with `uv run python`

Aggregate-only history (the historical T10 shape):

```sh
sh .claude/skills/verify-cygnus/make-fixtures.sh <scratch>
uv run python scripts/audit_health.py --run-dir <scratch> --step 10
```

Expected end state, exit code 0:

```json
{"attempt_id": "legacy-unidentified", "differences": {}, "discarded_attempts": [], "float_tolerance": 1e-12, "message": "aggregate-only history: per-sample evidence is absent; ties, paired, and cluster analysis cannot be inferred", "recomputed": null, "record_count": 0, "schema_version": 2, "status": "insufficient_evidence", "step": 10, "torn_final_lines": [], "unavailable_analyses": ["per_sample", "ties", "paired", "cluster"]}
```

The strict gate on the same input:

```sh
uv run python scripts/audit_health.py --run-dir <scratch> --step 10 --strict-evidence
```

Expected end state: exit code 2 and, on stdout, `{"message": "...aggregate-only...", "status": "error", "step": 10}` — the command's error envelope, not the reconciliation row. `recomputed` must be absent/null in both runs: no per-sample metric may be fabricated.

Negative check for the step selector:

```sh
uv run python scripts/audit_health.py --run-dir <scratch> --step 99
```

Expected: exit 2, `{"status": "error", "step": 99, "message": "missing aggregate health row for step 99"}`.

## Gotchas

- Full reconciliation (`"status": "matched"`) cannot be driven from a checkout alone: it needs `health_rollouts.jsonl` with per-sample audit rows plus matching `health_payloads.jsonl`, which only a training run (or the test harness `tests/adapters/test_health_audit.py::AuditFixture`) writes. A journey for `matched` that has no real artifacts must fail and say so — do not hand-write audit rows until they reconcile.
- The strict-gate JSON is a *different shape* from the normal row: status `error`, no `unavailable_analyses`. Assert the exit code, not the enrichment.
- A missing `--run-dir` or a run dir without `health_metrics.jsonl` does not crash: it exits 2 with `{"status": "error", "message": "missing aggregate health row for step <step>"}`. That message means "nothing saved for this step", not "the file is corrupt".
- The command reads `torn_final_lines` from partially written JSONL tails and reports them rather than failing; a torn tail is a valid observation, not an error.

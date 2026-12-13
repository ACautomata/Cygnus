---
name: verify-cygnus
description: Drive the Cygnus framework's offline entry points the way a researcher does — the scripted-scorer CLI and the saved-artifact health diagnostics — and capture user-visible evidence. Use when a change touches cygnus/cli.py, cygnus/reward/, cygnus/health/, scripts/audit_health.py, scripts/report_health_evidence.py, or the JSONL/JSON output shapes they write.
---

# Verify Cygnus

Cygnus is a research framework. Its user surface is offline: a Python package plus commands that read saved JSONL artifacts and print rewards, calibration numbers, and health-evidence JSON. There is no server, port, database, or checkpoint load in any step below — so "launch" is just building the environment once, and each drive is one independent process.

Repository root: the worktree or checkout that contains this skill's parent `.claude/` directory. Every command below runs from that root.

## Launch

```sh
uv sync
```

This creates `.venv/`, installs `math-verify`, `pyyaml`, `pytest`, and the `cygnus` package in editable form. It is idempotent; re-run it after `pyproject.toml` or `uv.lock` changes.

Ready means imports resolve in this checkout, not merely that `uv` exited 0:

```sh
uv run python -c "import cygnus.cli, cygnus.reward.entry, cygnus.health.bootstrap; print(cygnus.__file__)"
```

The printed path must be under the root you are standing in. A path inside `.venv/lib/.../site-packages/cygnus` means an installed copy shadows the checkout — stop and fix the environment.

There is nothing to tear down: no process, port, or data directory is created by the app. Only the scratch directory from the Drive steps needs removal.

## Doctor

Run this first whenever a drive behaves oddly (wrong numbers, stale-looking output, import errors):

```sh
git rev-parse --short HEAD
git status --porcelain
uv run python -c "import sys, cygnus, math_verify, yaml; print(sys.executable); print(cygnus.__file__)"
```

It answers: which revision am I driving, is the tree dirty (evidence must record the dirty state), and does the interpreter see this checkout plus its dependencies. A missing `math_verify` means `uv sync` has not run.

## Drive

Each drive is one command. Paths are arguments; nothing is read from the environment or CWD implicitly.

Scoring CLI (defaults to `examples/`):

```sh
uv run python -m cygnus.cli
uv run python -m cygnus.cli --confidence-source none
uv run python -m cygnus.cli --confidence-source rollout_tag
uv run python -m cygnus.cli --rollouts <rollouts.jsonl> --scorer <scorer.json>
```

Offline health audit of one saved step:

```sh
uv run python scripts/audit_health.py --run-dir <run-dir> --step <step>
uv run python scripts/audit_health.py --run-dir <run-dir> --step <step> --strict-evidence
```

Offline health evidence report:

```sh
uv run python scripts/report_health_evidence.py --history-aggregate <health_metrics.jsonl> \
    --output-json <evidence.json> --output-report <evidence.txt>
uv run python scripts/report_health_evidence.py --history-aggregate <health_metrics.jsonl> --strict-evidence
```

The per-feature drive recipes, selectors-free user paths, and expected end states live in `features/`. Read the one matching your change before driving.

## Evidence

Write every proof into a fresh timestamped directory outside the repo so it survives cleanup and never enters git:

```sh
EVIDENCE="$HOME/.cygnus-verification/evidence/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$EVIDENCE/scratch"
```

For each drive, capture stdout+stderr and the exit code separately:

```sh
uv run python -m cygnus.cli > "$EVIDENCE/cli.stdout" 2> "$EVIDENCE/cli.stderr"; echo "exit=$?" > "$EVIDENCE/cli.exit"
```

Write `$EVIDENCE/revision.txt` from the Doctor commands (`git rev-parse HEAD`, `git status --porcelain`). Proof standards:

- Exercise the command a researcher runs, with its real flags. Do not call the Python classes directly to "prove" a CLI change.
- Capture the action and the resulting state: stdout lines, exit code, and every file the command was asked to write (`--output-json`, `--output-report`), not just the terminal text.
- Check side effects against the content: an exit code of 0 with an invented interval in the report is a failure, not a pass.
- `--strict-evidence` is a gate, not a mode: prove it by the non-zero exit code, not by the flag name. `scripts/audit_health.py` exits 2 with a `{"status": "error"}` envelope; `scripts/report_health_evidence.py` exits 3 while still printing the `insufficient_evidence` report. Both are correct behaviors — do not "fix" one to match the other.
- The only substitute for production is the scripted scorer (`examples/scripted-scorer.json` or a fixture) and the aggregate-only metrics fixture. Both sit on real production boundaries (`ScriptedScorer`, saved JSONL). `math-verify` still runs for real; never bypass it to make a journey pass.

A journey that lacks a precondition (for example, no per-sample health audit exists for a real training run) reports a failure with the reason. Record the reason in the matching feature file's Gotchas; do not weaken the journey.

## Cleanup

Remove the scratch fixtures you created:

```sh
rm -rf "$EVIDENCE/scratch"
```

Leave `$EVIDENCE/*.stdout`, `*.stderr`, `*.exit`, `revision.txt`, and any output files the commands wrote. Never delete the evidence directory as part of cleanup. Never kill processes by name — these drives start no long-lived process, so there is nothing to kill.

## Helpers

`make-fixtures.sh` writes the saved-artifact fixtures used by the drive recipes:

```sh
sh .claude/skills/verify-cygnus/make-fixtures.sh "$EVIDENCE/scratch"
```

It writes `cli-rollouts.jsonl`, `cli-scorer.json`, and `health_metrics.jsonl`. It overwrites those three files in the target directory and touches nothing else.

## Features

- [features/README.md](features/README.md) — index of the mapped features.

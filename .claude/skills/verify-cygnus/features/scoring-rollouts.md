# Score rollouts

Turns a JSONL file of rollouts into per-rollout rewards, diagnostics, and one calibration report. This is the user-visible form of the rubric-rlcr reward entry: the user supplies the policy's solve segments and a scripted scoring segment per rollout, and reads back reward, format, outcome, confidence, parse status, Brier term, the reward shape and its gate terms, then AUROC / Brier / ECE and the shape the run scored with.

## Sub-features

- Three confidence sources, selected with `--confidence-source`:
  - `scoring_segment` (default): confidence parsed from the scoring segment, re-asked once on failure, then imputed from the group mean (0.5 when the group has no valid confidence).
  - `none`: no confidence, no Brier term; the reward is `0.5 + 0.5 * outcome` on a format-valid rollout.
  - `rollout_tag`: confidence read from the solve segment's `<confidence>` tag; the format variant becomes `tabc`, so the solve segment must end with `<analysis>...</analysis><confidence>...</confidence>`.
- Format gating: a solve segment that does not match the variant's tag order gets reward 0, outcome 0, and Brier term 0 regardless of the scorer.
- Two reward shapes, selected with `--reward-shape`:
  - `paper` (default): `0.5 + 0.5 * outcome + 0.5 * brier`; `gate` and `shape_term` print `n/a`.
  - `bimodal`: the confidence gate joins four corners (correct peak 1.5, self-aware peak 1.3, underestimation trough 0.7, overconfidence trough 0.05); `--reward-tau` sets the gate width (default 0.2, a finite width in `(0, 1]`). `shape_term` is the bimodal reward minus the paper reward at the same outcome and confidence.
- Calibration report over every rollout that carries a confidence value.

## How to get to it (user POV)

From the repo root, after `uv sync`:

```sh
uv run python -m cygnus.cli
```

The command defaults to `examples/rubric-rlcr-rollouts.jsonl` and `examples/scripted-scorer.json`. A user with their own artifacts passes `--rollouts <file> --scorer <file>`. No config file, environment variable, or service is involved.

## Driving it with `uv run python`

Baseline, shipped examples:

```sh
uv run python -m cygnus.cli
```

Expected end state (exact numbers are pinned by `tests/reward/test_cli.py` and `examples/`):

```text
rollout r1 reward=1.495 format=1 outcome=1 confidence=0.900 parse_status=success brier_term=0.990 shape=paper gate=n/a shape_term=n/a
...
rollout r6 reward=0.835 format=1 outcome=0 confidence=0.575 parse_status=imputed brier_term=0.669 shape=paper gate=n/a shape_term=n/a
calibration n=6 AUROC=1.000 Brier=0.174 ECE=0.262
reward_shape=paper tau=0.200
```

The last line always names the shape the run scored with and its tau (the paper shape
records its unused default `0.200`). Every rollout line ends with
`shape=... gate=... shape_term=...`; both terms are `n/a` for the paper shape.

Exit code 0. The six parse statuses must include `success`, `reasked_success` (r2, re-ask succeeded), and `imputed` (r3 and r6, group mean).

Other confidence sources on the same examples:

```sh
uv run python -m cygnus.cli --confidence-source none
uv run python -m cygnus.cli --confidence-source rollout_tag
```

Expected: `none` prints `confidence=n/a parse_status=not_applicable brier_term=0.000` for every rollout, rewards `1.000` / `0.500`, and `calibration n=0 AUROC=n/a Brier=n/a ECE=n/a`. `rollout_tag` prints `format=0 reward=0.000 parse_status=failed` for every rollout, because the example solve segments carry no `<analysis>`/`<confidence>` tail — this proves the `tabc` format variant is actually applied.

Custom artifacts, proving format gating on real code:

```sh
uv run python .claude/skills/verify-cygnus/make-fixtures.sh <scratch>
uv run python -m cygnus.cli --rollouts <scratch>/cli-rollouts.jsonl --scorer <scratch>/cli-scorer.json
```

Expected end state, exit code 0:

```text
rollout a1 reward=1.455 format=1 outcome=1 confidence=0.700 parse_status=success brier_term=0.910 shape=paper gate=n/a shape_term=n/a
rollout a2 reward=0.000 format=0 outcome=0 confidence=0.900 parse_status=reasked_success brier_term=0.000 shape=paper gate=n/a shape_term=n/a
calibration n=2 AUROC=0.000 Brier=0.450 ECE=0.600
reward_shape=paper tau=0.200
```

`a2` (a solve segment with no tags) has its scoring segment re-asked once (`parse_status=reasked_success`, confidence `0.900`) but still gets `format=0 outcome=0 reward=0.000 brier_term=0.000`. So a valid re-ask does not rescue a format failure.

Bimodal shape, proving the four corners through the CLI:

```sh
uv run python -m cygnus.cli \
    --rollouts examples/bimodal-corners-rollouts.jsonl \
    --scorer examples/scripted-scorer-corners.json \
    --reward-shape bimodal
```

Expected rewards `1.500` / `1.300` / `0.700` / `0.050`, every line `shape=bimodal`,
`gate` exactly `1.000` or `0.000` at the corners, and the trailing line
`reward_shape=bimodal tau=0.200`. `--reward-tau 0.3` leaves the four corner rewards
unchanged (the gate still takes 0 and 1 exactly at the corners; interior confidences move
with tau) and the trailing line reports `tau=0.300`.

## Gotchas

- A malformed rollouts row is not a clean error: `{"rollout_id": "a1", "group_id": "g1"}` exits 1 with a Python traceback ending `ValueError: <path>:1: missing field 'question'`. If a change is supposed to turn this into a clean diagnostic, this journey is the one to update.
- Calibration includes rollouts whose format failed: the format failure zeroes the reward, but the parsed confidence and the forced outcome 0 still enter AUROC/Brier/ECE. In the custom fixtures that is why `AUROC=0.000` appears with one correct and one incorrect rollout.
- Imputation is per `group_id`, not per file. Two failures in the same group both receive that group's mean of valid confidences; a group with no valid confidence receives 0.5.
- `--reward-tau` above `1.0`, `inf`, or `nan` is rejected before scoring; the gate cannot normalise a width that wide.
- The scorer script is keyed by `rollout_id`. A rollout missing from the script makes `ScriptedScorer` raise; that is a fixture error, not a product behavior to assert.

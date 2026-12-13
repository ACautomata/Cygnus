---
name: verify-calibration-metrics
description: Formally verify that the calibration metrics in cygnus/reward/calibration.py (AUROC with ties, Brier score, ECE binning) equal their exact definitions for every input in scope, not just the cases in tests. Use before trusting a change to the metrics that feed health evidence, eval reports, and the reward entry, or when a research number looks off.
---

# Verify the calibration metrics

**The promise.** Every AUROC, Brier, and ECE number in Cygnus — health evidence, eval reports, the per-batch calibration line the CLI prints — comes from `cygnus/reward/calibration.py`. A wrong tie rule or a bin edge off by one silently shifts every downstream comparison (paired bootstrap intervals, AUROC >= 0.6 criteria, before/after deltas) without failing any test that does not happen to cover that case.

**The property.** For every multiset of (confidence, outcome) pairs where confidences come from `{0.0, 0.1, ..., 1.0}` and the multiset has 0 to 5 pairs:

1. `Calibrator.auroc` equals the pairwise definition — each positive/negative pair scores 1 when the positive confidence is larger, 0.5 when equal, 0 when smaller — or `None` when one class is absent.
2. `Calibrator.brier_score` equals the mean squared `(confidence - outcome)`, or `None` on an empty input.
3. `Calibrator.expected_calibration_error` with `n_bins` in `{1, 2, 3, 10}` equals the equal-width definition with half-open `[lower, upper)` bins and infinite outer edges, or `None` on an empty input.
4. Each defined metric lies in `[0, 1]`.
5. Each metric is invariant to input order.

**The harm if it breaks.** A tie-handling change that scores ties as losses drives AUROC negative (the verifier shows `-0.5` on `[(0.0,0), (0.0,1), (0.0,1)]`), and a health report would present it as a real degradation. A bin-edge change moves ECE on every point that sits on an edge, which is common because confidences are often round decimals.

## Why this tool

No SMT-backed verifier is installed for this Python stack, and the only trustworthy Python-level tools here would either re-model the functions (CrossHair is not a repo dependency and float support is approximate) or weaken the check. So the verification runs the real code over *every* case in a finite, explicitly stated domain, and compares against reference definitions coded independently in `check_calibration.py` (`ReferenceMetrics`, O(n²), no shared code with the product). This is a proof by exhaustion over that domain — not a proof over all floats.

Scope, honestly: size ≤ 5 by default (80,730 cases, ~4 s), `--max-size 6` for 376,740 cases (~20 s). Not covered: confidences outside the lattice or inside a bin (arbitrary floats), NaN/±inf inputs, n > 6, negative `n_bins`, the `report()` filtering of `confidence is None`, the length-mismatch `ValueError` in `_pairs`, and the bootstrap/percentile code in `cygnus/health/bootstrap.py`. Order invariance is checked with one fixed-seed shuffle per case, not every permutation.

## Run it

```sh
uv run python .claude/skills/verify-calibration-metrics/check_calibration.py
```

Everything comes from the repo's own `uv` environment; no extra tool to install, no network. Expected output, exit code 0:

```json
{"checked_cases": 80730, "failure_count": 0, "failures": [], "lattice": [0.0, 0.1, ..., 1.0], "tolerance": 1e-12}
```

Deeper run (still cheap): `--max-size 6`. Narrower, when iterating on ECE only: `--bins 10 --max-size 4`.

## Read a counterexample

Exit code 1 and a `failures` list. Each entry names the check, the actual/expected values, and the exact input `pairs` as `(confidence, outcome)`:

- `auroc` / `auroc_range`: the rank-sum tie handling in `Calibrator.auroc` (the average-rank loop at `cygnus/reward/calibration.py:36-51`).
- `ece_bins=<n>` / `ece_range_bins=<n>`: the edge list and `bisect` call in `expected_calibration_error` (`cygnus/reward/calibration.py:67-101`).
- `brier` / `brier_range`: `brier_score`.
- `*_order`: a metric that depends on input order.

Values agree within `1e-12` absolute. Float sums may differ in the last bits; that is not a failure.

## Real bug or intended change?

The references encode the definitions the repo claims (tie = half pair, half-open bins, mean squared Brier). Before changing anything:

1. Confirm the intended convention from the code comments, `docs/adr/`, `GLOSSARY.md`, and the consumer that motivates it. If the intended convention genuinely changes, update `ReferenceMetrics` *and* the product tests that pin the old convention (`tests/adapters/test_health.py`, `tests/adapters/test_health_confidence.py`, `tests/health/test_bootstrap.py`) in the same change — never relax the reference to make a failure disappear.
2. If the product tests still pass and only the verifier fails, you are looking at a real bug the tests do not reach. Report it; do not change product code unless the user asks.

## Proven able to fail

Confirmed at sync commit `8f864f8` by breaking the real code and re-running:

- Tie handling replaced by `average_rank = float(index + 1)`: `--max-size 3` reports 429 failures, first `auroc actual=0.0 expected=0.5` on `[[0.0, 0], [0.0, 1]]`, plus `auroc_range auroc=-0.5`.
- `bisect_right` replaced by `bisect_left` (bin boundaries shift): `--max-size 3 --bins 2 10` reports 328 failures, first `ece_bins=10 actual=0.45 expected=0.55` on `[[0.0, 1], [0.1, 0]]`.

Both scratches were reverted (`git checkout -- cygnus/reward/calibration.py`) and the verifier returned to 0 failures.

## Keep it in step with the code

**Coverage record:** `cygnus/reward/calibration.py` — `Calibrator.auroc`, `Calibrator.brier_score`, `Calibrator.expected_calibration_error`. **Last confirmed against:** `8f864f8` (2026-12-13).

If `git diff 8f864f8 -- cygnus/reward/calibration.py` is non-empty, re-read the diff before trusting a green run: the verifier may still pass while describing an older contract. After confirming that the verification still describes the new code, move "Last confirmed against" to the new commit. If the change is intentional (new convention, new metric), extend `ReferenceMetrics` and the case domain first, then move the commit. `/maintain-formal-verification-skill` walks this loop.

"""Command-line demo: score a JSONL rollout file with a scripted scorer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .reward.entry import BatchResult, score_batch
from .reward.model import ConfidenceSource, RewardConfig, RolloutRecord
from .reward.rubric import ScoringRequest
from .reward.scorer import ReaskRequest

DEFAULT_ROLLOUTS = "examples/rubric-rlcr-rollouts.jsonl"
DEFAULT_SCORER = "examples/scripted-scorer.json"


class ScriptedScorer:
    """A deterministic scorer backed by a JSON script.

    The script maps ``rollout_id`` to ``{"score": ..., "reask": ...}``.
    Missing entries produce an empty response, which exercises imputation.
    """

    def __init__(self, script: dict[str, dict[str, str]]):
        self._script = script

    def score(self, request: ScoringRequest) -> str:
        return self._script.get(request.record.rollout_id, {}).get("score", "")

    def reask(self, request: ReaskRequest) -> str:
        return self._script.get(request.record.rollout_id, {}).get("reask", "")


def load_records(path: Path) -> list[RolloutRecord]:
    records: list[RolloutRecord] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            try:
                records.append(
                    RolloutRecord(
                        rollout_id=str(payload["rollout_id"]),
                        group_id=str(payload["group_id"]),
                        question=payload["question"],
                        solve_segment=payload["solve_segment"],
                        gold_answer=str(payload["gold_answer"]),
                    )
                )
            except KeyError as exc:
                raise ValueError(
                    f"{path}:{line_number}: missing field {exc.args[0]!r}"
                ) from exc
    return records


def load_script(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: scorer script must be a JSON object")
    return payload


def _format_number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def print_result(result: BatchResult) -> None:
    for entry in result.entries:
        diagnostic = entry.diagnostic
        print(
            f"rollout {diagnostic.rollout_id} "
            f"reward={entry.reward:.3f} "
            f"format={diagnostic.format} "
            f"outcome={diagnostic.outcome} "
            f"confidence={_format_number(diagnostic.confidence)} "
            f"parse_status={diagnostic.parse_status.value} "
            f"brier_term={diagnostic.brier_term:.3f}"
        )

    report = result.calibration
    print(
        f"calibration n={report.n} "
        f"AUROC={_format_number(report.auroc)} "
        f"Brier={_format_number(report.brier_score)} "
        f"ECE={_format_number(report.ece)}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score rollouts with the rubric-rlcr reward entry."
    )
    parser.add_argument("--rollouts", default=DEFAULT_ROLLOUTS)
    parser.add_argument("--scorer", default=DEFAULT_SCORER)
    parser.add_argument(
        "--confidence-source",
        choices=[source.value for source in ConfidenceSource],
        default=ConfidenceSource.SCORING_SEGMENT.value,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = load_records(Path(args.rollouts))
    script = load_script(Path(args.scorer))
    config = RewardConfig(ConfidenceSource(args.confidence_source))
    result = score_batch(records, ScriptedScorer(script), config)
    print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

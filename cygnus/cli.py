"""Command-line demo: score a JSONL rollout file with a scripted scorer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from cygnus.adapters.scripted_scorer import ScriptedScorer
from cygnus.reward.calibration import Calibrator
from cygnus.reward.entry import BatchResult, RewardEntry
from cygnus.reward.model import (
    ConfidenceSource,
    RewardConfig,
    RewardShapeKind,
    RolloutRecord,
)
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.rules import (
    AnswerExtractor,
    FormatRule,
    OutcomeJudge,
    RewardFormula,
)
from cygnus.reward.scorer import Scorer

DEFAULT_ROLLOUTS = "examples/rubric-rlcr-rollouts.jsonl"
DEFAULT_SCORER = "examples/scripted-scorer.json"


class DemoCommand:
    """The command-line demonstration of the reward entry."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        records = self.load_records(Path(args.rollouts))
        script = self.load_script(Path(args.scorer))
        config = RewardConfig(
            ConfidenceSource(args.confidence_source),
            reward_shape=RewardShapeKind(args.reward_shape),
            reward_tau=args.reward_tau,
        )
        scorer = ScriptedScorer(script)
        result = self.reward_entry(scorer, config).score_batch(records)
        self.print_result(result, config)
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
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
        parser.add_argument(
            "--reward-shape",
            choices=[shape.value for shape in RewardShapeKind],
            default=RewardShapeKind.PAPER.value,
        )
        parser.add_argument("--reward-tau", type=float, default=0.2)
        return parser

    def load_records(self, path: Path) -> list[RolloutRecord]:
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

    def load_script(self, path: Path) -> dict[str, dict[str, str]]:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: scorer script must be a JSON object")
        return payload

    def reward_entry(self, scorer: Scorer, config: RewardConfig) -> RewardEntry:
        confidence_parser = ConfidenceParser()
        return RewardEntry(
            scorer=scorer,
            config=config,
            rubric=Rubric(),
            confidence_parser=confidence_parser,
            format_rule=FormatRule(confidence_parser),
            answer_extractor=AnswerExtractor(),
            outcome_judge=OutcomeJudge(),
            reward_formula=RewardFormula(),
            calibrator=Calibrator(),
        )

    def print_result(self, result: BatchResult, config: RewardConfig) -> None:
        for entry in result.entries:
            diagnostic = entry.diagnostic
            print(
                f"rollout {diagnostic.rollout_id} "
                f"reward={entry.reward:.3f} "
                f"format={diagnostic.format} "
                f"outcome={diagnostic.outcome} "
                f"confidence={self.format_number(diagnostic.confidence)} "
                f"parse_status={diagnostic.parse_status.value} "
                f"brier_term={diagnostic.brier_term:.3f} "
                f"shape={diagnostic.reward_shape} "
                f"gate={self.format_number(diagnostic.gate)} "
                f"shape_term={self.format_number(diagnostic.shape_term)}"
            )

        report = result.calibration
        print(
            f"calibration n={report.n} "
            f"AUROC={self.format_number(report.auroc)} "
            f"Brier={self.format_number(report.brier_score)} "
            f"ECE={self.format_number(report.ece)}"
        )
        print(
            f"reward_shape={config.reward_shape.value} "
            f"tau={config.reward_tau:.3f}"
        )

    def format_number(self, value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"


def main(argv: Sequence[str] | None = None) -> int:
    return DemoCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

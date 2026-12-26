"""Compare saved health labels with the fixed RLCR upstream label rules.

Example::

    cygnus audit health-protocols --run-dir /persistent/run \
        --step 10 --train-questions /persistent/train-questions.jsonl \
        --output /persistent/run/health-protocol-comparison.json

The train-questions JSONL must contain one exact question string per row in
its ``question`` field. This command performs serial judging on the caller's
thread. It never generates text, loads a model, or contacts training.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from cygnus.adapters.health_comparison import HealthUpstreamComparison
from cygnus.adapters.train_questions import TrainQuestionReader


class HealthComparisonCommand:
    """CLI adapter for the public offline health comparison report."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        run_dir = Path(args.run_dir) if args.run_dir else None
        audit = (
            Path(args.audit)
            if args.audit
            else (run_dir / "health_rollouts.jsonl" if run_dir else None)
        )
        if audit is None:
            print("one of --run-dir or --audit is required", file=sys.stderr)
            return 2
        try:
            report = HealthUpstreamComparison().compare(
                audit_path=audit,
                step=args.step,
                train_questions=TrainQuestionReader().read(args.train_questions),
                attempt_id=args.attempt_id,
            )
            serialized = (
                json.dumps(
                    report.as_row(), ensure_ascii=False, indent=2, sort_keys=True
                )
                + "\n"
            )
            if args.output:
                Path(args.output).write_text(serialized, encoding="utf-8")
            else:
                print(serialized, end="")
        except (OSError, ValueError) as error:
            print(
                json.dumps(
                    {"status": "error", "step": args.step, "message": str(error)},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                file=sys.stderr,
            )
            return 2
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog="cygnus audit health-protocols",
            description=(
                "Recompute training and upstream evaluation labels from saved "
                "health responses, with full and train-overlap-deduplicated views."
            )
        )
        parser.add_argument(
            "--run-dir", help="directory containing health_rollouts.jsonl"
        )
        parser.add_argument("--audit", help="override health_rollouts.jsonl path")
        parser.add_argument("--step", required=True, type=int)
        parser.add_argument("--attempt-id")
        parser.add_argument(
            "--train-questions",
            help='local JSONL with a "question" string per row',
        )
        parser.add_argument("--output", help="write JSON here instead of stdout")
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return HealthComparisonCommand().run(argv)

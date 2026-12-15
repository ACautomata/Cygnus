"""Create reproducible offline health JSON and readable reports.

Example::

    python scripts/report_health_evidence.py --before-audit saved/before.jsonl \
        --after-audit saved/after.jsonl --before-step 0 --after-step 10 \
        --train-questions saved/train.jsonl --output-json health-evidence.json \
        --output-report health-evidence.txt

Only saved artifacts are read. Aggregate-only history explicitly reports
insufficient evidence and never falls back to independent-rollout intervals.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from cygnus.adapters.health_evidence import (
    HealthEvidenceReportService,
    HealthEvidenceTextRenderer,
)
from cygnus.health.bootstrap import BootstrapConfig
from scripts.compare_health_protocols import TrainQuestionReader


class HealthEvidenceReportCommand:
    """CLI adapter for the public saved-artifact evidence composer."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        try:
            report = HealthEvidenceReportService().build(
                before_audit=args.before_audit,
                after_audit=args.after_audit,
                before_step=args.before_step,
                after_step=args.after_step,
                train_questions=TrainQuestionReader().read(args.train_questions),
                train_questions_path=args.train_questions,
                history_aggregate=args.history_aggregate,
                before_attempt_id=args.before_attempt_id,
                after_attempt_id=args.after_attempt_id,
                config=BootstrapConfig(
                    seed=args.seed,
                    resample_count=args.resamples,
                    confidence_level=args.confidence_level,
                ),
            )
            serialized = (
                json.dumps(
                    report.as_row(), ensure_ascii=False, indent=2, sort_keys=True
                )
                + "\n"
            )
            if args.output_json:
                Path(args.output_json).write_text(serialized, encoding="utf-8")
            else:
                print(serialized, end="")
            if args.output_report:
                Path(args.output_report).write_text(
                    HealthEvidenceTextRenderer().render(report), encoding="utf-8"
                )
        except (OSError, ValueError) as error:
            print(
                json.dumps({"status": "error", "message": str(error)}, sort_keys=True),
                file=sys.stderr,
            )
            return 2
        if args.strict_evidence and report.status != "complete":
            return 3
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Offline #27/#28 composition and paired cluster bootstrap."
        )
        parser.add_argument("--before-audit")
        parser.add_argument("--after-audit")
        parser.add_argument("--before-step", type=int, default=0)
        parser.add_argument("--after-step", type=int, default=10)
        parser.add_argument("--train-questions")
        parser.add_argument("--history-aggregate")
        parser.add_argument("--before-attempt-id")
        parser.add_argument("--after-attempt-id")
        parser.add_argument("--strict-evidence", action="store_true")
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--resamples", type=int, default=1000)
        parser.add_argument("--confidence-level", type=float, default=0.95)
        parser.add_argument("--output-json")
        parser.add_argument("--output-report")
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return HealthEvidenceReportCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

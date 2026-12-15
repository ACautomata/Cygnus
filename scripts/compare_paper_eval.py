"""Generate the two-paper-checkpoint comparison from full summary.json files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from cygnus.adapters.paper_comparison import (
    EvaluationSummary,
    PaperComparison,
    PaperReference,
)


class PaperComparisonCommand:
    """Command-line composition root for the paper comparison report."""

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Compare complete Cygnus summary.json artifacts with the "
                "paper's RLCR-math and RLVR-math metrics."
            )
        )
        parser.add_argument(
            "--result",
            action="append",
            required=True,
            metavar="MODEL=SUMMARY_JSON",
            help=(
                "full one-model evaluation summary; repeat for RLCR-math, "
                "RLVR-math, and optionally rubric-rlcr"
            ),
        )
        parser.add_argument(
            "--reference",
            default="configs/eval/paper-reference.json",
            help="paper reference JSON",
        )
        parser.add_argument(
            "--output",
            default=None,
            help="Markdown output path; default: stdout",
        )
        return parser

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        try:
            results = {}
            for value in args.result:
                model, path = self.parse_result(value)
                if model in results:
                    raise ValueError(f"duplicate --result for model {model!r}")
                results[model] = EvaluationSummary.load(path, expected_model=model)
            table = PaperComparison(
                PaperReference.load(Path(args.reference))
            ).render(results)
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        if args.output is None:
            print(table, end="")
        else:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(table, encoding="utf-8")
        return 0

    def parse_result(self, value: str) -> tuple[str, Path]:
        model, separator, path = value.partition("=")
        if not separator or not model or not path:
            raise ValueError("--result must have the form MODEL=SUMMARY_JSON")
        return model, Path(path)


def main(argv: Sequence[str] | None = None) -> int:
    return PaperComparisonCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

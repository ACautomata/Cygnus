"""Generate the paper-checkpoint and T11 cross-stack comparison reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from cygnus.adapters.comparison_report import (
    CrossStackComparisonReport,
    T10AcceptanceEvidence,
)
from cygnus.adapters.paper_comparison import (
    EvaluationSummary,
    PaperComparison,
    PaperReference,
)
from cygnus.evaluation.protocol import ProtocolEvidence


class PaperComparisonCommand:
    """Command-line composition root for the paper and T11 comparison reports."""

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Compare complete Cygnus summary.json artifacts with the "
                "paper's RLCR-math and RLVR-math metrics; with --t10-report, "
                "render the T11 cross-stack report and spec hypothesis verdict."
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
            "--t10-report",
            default=None,
            metavar="REPORT_JSON",
            help=(
                "T10 run report.json (from scripts/report_rubric_rlcr_run.py); "
                "required for the T11 cross-stack conclusion"
            ),
        )
        parser.add_argument(
            "--require-final",
            action="store_true",
            help="fail unless --t10-report is supplied and the T11 report renders",
        )
        parser.add_argument(
            "--math500-diagnostics",
            default=None,
            metavar="DIRECTORY",
            help=(
                "frozen T8 MATH-500 audit artifacts directory "
                "(rejudge and degeneracy JSON files)"
            ),
        )
        parser.add_argument(
            "--protocol-evidence",
            action="append",
            default=[],
            metavar="EVIDENCE_JSON",
            help=(
                "legacy evaluation protocol evidence bound by summary/source "
                "SHA-256; repeat for each legacy summary without max_model_len"
            ),
        )
        parser.add_argument(
            "--output",
            default=None,
            help="Markdown output path; default: stdout",
        )
        parser.add_argument(
            "--json-output",
            default=None,
            metavar="JSON_PATH",
            help="machine-auditable T11 report JSON output path (requires --t10-report)",
        )
        return parser

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        try:
            if args.require_final and args.t10_report is None:
                raise ValueError("--require-final requires --t10-report REPORT_JSON")
            if args.json_output is not None and args.t10_report is None:
                raise ValueError("--json-output requires --t10-report REPORT_JSON")
            results = {}
            for value in args.result:
                model, path = self.parse_result(value)
                if model in results:
                    raise ValueError(f"duplicate --result for model {model!r}")
                results[model] = EvaluationSummary.load(path, expected_model=model)
            reference = PaperReference.load(Path(args.reference))
            protocol_evidence = tuple(
                ProtocolEvidence.load(Path(path))
                for path in args.protocol_evidence
            )
            if args.t10_report is not None:
                t10_report = T10AcceptanceEvidence.load(Path(args.t10_report))
                report = CrossStackComparisonReport(
                    reference,
                    protocol_evidence,
                    math500_diagnostics=(
                        Path(args.math500_diagnostics)
                        if args.math500_diagnostics is not None
                        else None
                    ),
                )
                table = report.render(results, t10_report)
                if args.json_output is not None:
                    audit = json.dumps(
                        report.as_dict(results, t10_report),
                        ensure_ascii=False,
                        indent=2,
                    ) + "\n"
                    json_path = Path(args.json_output)
                    json_path.parent.mkdir(parents=True, exist_ok=True)
                    json_path.write_text(audit, encoding="utf-8")
            else:
                table = PaperComparison(reference).render(results)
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

"""Generate report.json and report.md for a rubric-rlcr training run."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from cygnus.adapters.run_report import RunReportGenerator
from cygnus.evaluation.protocol import ProtocolEvidence


class RunReportCommand:
    """Command-line entry point for the run report generator."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        try:
            protocol_evidence = tuple(
                ProtocolEvidence.load(Path(path))
                for path in args.protocol_evidence
            )
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        report = RunReportGenerator(
            protocol_evidence=protocol_evidence
        ).generate(Path(args.run_dir))
        print(f"REPORT {Path(args.run_dir) / 'report.md'}")
        print(f"STATUS {report.overall_status}")
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Evaluate the three rubric-rlcr acceptance criteria from "
                "frozen run artifacts; smoke runs remain INCOMPLETE."
            )
        )
        parser.add_argument("run_dir", help="run directory on the checkpoint volume")
        parser.add_argument(
            "--protocol-evidence",
            action="append",
            default=[],
            metavar="EVIDENCE_JSON",
            help=(
                "legacy evaluation protocol evidence bound by summary/source "
                "SHA-256; required when the frozen summary predates "
                "max_model_len metadata"
            ),
        )
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return RunReportCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

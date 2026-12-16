"""Generate the five-section HotPotQA-Modified run report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from cygnus.adapters.hotpotqa_report import (
    HotpotQaReportBuilder,
    HotpotQaReportWriter,
)


class HotpotQaReportCommand:
    """Command-line entry point for the HotPotQA report generator."""

    def __init__(self) -> None:
        self.builder = HotpotQaReportBuilder()
        self.writer = HotpotQaReportWriter()

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        run_dir = Path(args.run_dir)
        if not run_dir.is_dir():
            print(f"ERROR: run directory does not exist: {run_dir}", file=sys.stderr)
            return 2
        report = self.builder.build(
            run_dir,
            smoke_run_dir=(
                Path(args.smoke_run_dir) if args.smoke_run_dir else None
            ),
            full_run_dir=(
                Path(args.full_run_dir) if args.full_run_dir else None
            ),
            publish_location=args.publish_location,
        )
        self.writer.write(run_dir, report)
        print(f"REPORT {run_dir / 'report.md'}")
        print(f"STATUS {report.overall_status}")
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Generate the HotPotQA-Modified run report from frozen launch, "
                "training, checkpoint, and held-out evaluation artifacts."
            )
        )
        parser.add_argument("run_dir", help="run directory on the persistent volume")
        parser.add_argument(
            "--smoke-run-dir",
            default=None,
            help="optional independent smoke run directory bound to the report",
        )
        parser.add_argument(
            "--full-run-dir",
            default=None,
            help="optional full run directory when the primary run is smoke",
        )
        parser.add_argument(
            "--publish-location",
            default=None,
            help="GitHub Release or artifact location recorded in the report",
        )
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return HotpotQaReportCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

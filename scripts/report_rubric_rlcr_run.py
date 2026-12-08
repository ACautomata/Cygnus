"""Generate report.json and report.md for a rubric-rlcr training run."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from cygnus.adapters.run_report import RunReportGenerator


class RunReportCommand:
    """Command-line entry point for the run report generator."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        report = RunReportGenerator().generate(Path(args.run_dir))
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
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return RunReportCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

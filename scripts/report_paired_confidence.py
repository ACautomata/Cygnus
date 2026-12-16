"""Render the paired dual-path confidence evaluation report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from cygnus.adapters.paired_report import PairedSummaryReport


class PairedReportCommand:
    """Command-line composition root for the paired-confidence report."""

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Render the paired dual-path confidence evaluation report "
                "from a paired summary.json artifact."
            )
        )
        parser.add_argument(
            "--summary",
            required=True,
            metavar="SUMMARY_JSON",
            help="paired evaluation summary.json artifact",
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
            help="machine-auditable report JSON output path",
        )
        return parser

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        try:
            report = PairedSummaryReport.load(Path(args.summary))
            markdown = report.render()
        except (OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        if args.json_output is not None:
            json_path = Path(args.json_output)
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(
                json.dumps(
                    report.as_dict(), ensure_ascii=False, indent=2
                )
                + "\n",
                encoding="utf-8",
            )
        if args.output is None:
            print(markdown, end="")
        else:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(markdown, encoding="utf-8")
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    return PairedReportCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

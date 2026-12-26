"""Render a fixed-checkpoint old/new rubric comparison report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from cygnus.adapters.prompt_comparison_report import RubricPromptComparisonReport


class RubricPromptComparisonReportCommand:
    """Reads summary.json and writes the auditable Markdown view."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        parser = argparse.ArgumentParser(
            prog="cygnus report prompt-comparison", description=__doc__
        )
        parser.add_argument("--summary", required=True)
        parser.add_argument("--output", default=None)
        args = parser.parse_args(argv)
        try:
            markdown = RubricPromptComparisonReport.load(args.summary).render()
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        if args.output is None:
            print(markdown, end="")
        else:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(markdown, encoding="utf-8")
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    return RubricPromptComparisonReportCommand().run(argv)

"""Summarize the deferred scoring evidence of one asynchronous run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from cygnus.adapters.deferred_scoring import DeferredScoringSummary


class DeferredScoringSummaryCommand:
    """Command that writes the two-weight-step summary for a run."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        payload = DeferredScoringSummary(Path(args.directory)).write(
            Path(args.output)
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Summarize Cygnus deferred scoring evidence."
        )
        parser.add_argument("directory")
        parser.add_argument("output")
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return DeferredScoringSummaryCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

"""Summarize the per-rollout reward diagnostics of one run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from cygnus.adapters.verl_reward import RewardDiagnosticsSummary


class DiagnosticsSummaryCommand:
    """Command that writes the reward summary JSON for a run directory."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        payload = RewardDiagnosticsSummary(Path(args.directory)).write(
            Path(args.output)
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Summarize Cygnus reward diagnostics."
        )
        parser.add_argument("directory")
        parser.add_argument("output")
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return DiagnosticsSummaryCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

"""Compute the scoring-segment time share of a rubric-rlcr run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from cygnus.adapters.metrics import ScoringCostReport


class ScoringCostCommand:
    """Command that joins reward diagnostics with per-step training metrics."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        reward_summary = json.loads(
            Path(args.reward_summary).read_text(encoding="utf-8")
        )
        metrics = [
            json.loads(line)
            for line in Path(args.metrics).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        payload = ScoringCostReport().compute(reward_summary, metrics)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Compute scoring-segment time shares."
        )
        parser.add_argument("reward_summary")
        parser.add_argument("metrics")
        parser.add_argument("output")
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return ScoringCostCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

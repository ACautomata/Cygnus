"""Continuously append timestamped hy-smi utilization samples to a run log."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from cygnus.adapters.hotpotqa_device_evidence import (
    DEFAULT_HY_SMI_BINARY,
    DEFAULT_INTERVAL_SECONDS,
    HotpotQaDeviceSampler,
)


class HotpotQaDeviceSamplerCommand:
    """CLI entry point for the background device utilization sampler."""

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Append timestamped per-card hy-smi utilization and memory "
                "samples to a persistent run log."
            )
        )
        parser.add_argument("--log", required=True, help="persistent log path")
        parser.add_argument(
            "--interval",
            type=float,
            default=DEFAULT_INTERVAL_SECONDS,
            help="seconds between samples (default 10)",
        )
        parser.add_argument(
            "--hy-smi",
            default=DEFAULT_HY_SMI_BINARY,
            help="hy-smi executable path",
        )
        parser.add_argument(
            "--max-samples",
            type=int,
            default=None,
            help="optional bounded number of samples (default run forever)",
        )
        return parser

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        try:
            sampler = HotpotQaDeviceSampler(
                log_path=Path(args.log),
                hy_smi_binary=args.hy_smi,
                interval_seconds=args.interval,
            )
            sampler.run(max_samples=args.max_samples)
        except ValueError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            return 0
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    return HotpotQaDeviceSamplerCommand().run(argv)

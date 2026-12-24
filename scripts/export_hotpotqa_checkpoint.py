#!/usr/bin/env python3
"""Merge the final HotPotQA FSDP checkpoint into servable HuggingFace weights.

Usage:
    uv run python scripts/export_hotpotqa_checkpoint.py <run-root-or-runs>
    uv run python scripts/export_hotpotqa_checkpoint.py <run-root-or-runs> --verify-only
    uv run python scripts/export_hotpotqa_checkpoint.py <run-root-or-runs> --force

The final checkpoint is ``checkpoints/global_step_312/actor/huggingface``.
``--verify-only`` validates the launch binding and exported weights without
running the merger. Migration rejects smoke runs, wrong steps, incomplete FSDP
shards, and incomplete merged weight indexes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cygnus.adapters.hotpotqa_checkpoint import (
    HotpotQaCheckpointExporter,
    ModelMergerRunner,
    SubprocessModelMerger,
)
from cygnus.adapters.hotpotqa_evaluation import (
    HotpotQaEvaluationBinding,
    HotpotQaFullRunResolver,
)


class HotpotQaCheckpointExportCommand:
    """CLI that exports or verifies the final merged checkpoint."""

    def __init__(
        self,
        runner: ModelMergerRunner | None = None,
        resolver: HotpotQaFullRunResolver | None = None,
    ) -> None:
        self.runner = runner
        self.resolver = resolver or HotpotQaFullRunResolver()

    def run(self, argv: list[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        if args.run_dir and args.run_dir_option:
            raise SystemExit(
                "provide the HotPotQA run directory once (positional or --run-dir)"
            )
        raw_run_dir = args.run_dir or args.run_dir_option
        if not raw_run_dir:
            raise SystemExit(
                "missing HotPotQA run directory (runs directory or run root)"
            )
        try:
            paths = self.resolver.resolve(Path(raw_run_dir))
            if args.verify_only:
                binding = HotpotQaEvaluationBinding.load(Path(raw_run_dir))
                print(f"VERIFIED {binding.checkpoint_dir}")
                return 0
            runner = self.runner or SubprocessModelMerger(
                python_executable=args.python_executable,
                environment=paths.environment,
            )
            exporter = HotpotQaCheckpointExporter(runner=runner)
            target = exporter.export(Path(raw_run_dir), force=args.force)
            print(f"MERGED {target}")
            return 0
        except (ValueError, RuntimeError) as error:
            raise SystemExit(f"HotPotQA checkpoint export failed: {error}") from error

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Merge the final HotPotQA FSDP checkpoint into servable "
                "HuggingFace weights under actor/huggingface."
            )
        )
        parser.add_argument(
            "run_dir",
            nargs="?",
            default=None,
            help="HotPotQA run root or runs directory",
        )
        parser.add_argument(
            "--run-dir",
            dest="run_dir_option",
            default=None,
            help="HotPotQA run root or runs directory",
        )
        parser.add_argument(
            "--verify-only",
            action="store_true",
            help="verify the bound checkpoint without running the merger",
        )
        parser.add_argument(
            "--force",
            action="store_true",
            help="re-run the merger even if valid HF weights already exist",
        )
        parser.add_argument(
            "--python-executable",
            default=None,
            help="Python executable containing verl.model_merger",
        )
        return parser


def main(argv: list[str] | None = None) -> int:
    return HotpotQaCheckpointExportCommand().run(argv)


if __name__ == "__main__":
    sys.exit(main())

"""Finalize one HotPotQA run: summaries, report, and non-silent status."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

from cygnus.adapters.hotpotqa_finalization import (
    LOG_FILE,
    HotpotQaPostprocessor,
)


class HotpotQaFinalizeCommand:
    """Command that writes HotPotQA summaries/report and status artifacts."""

    def __init__(self, scripts_dir: Path | None = None) -> None:
        self.scripts_dir = scripts_dir

    def build_parser(self):
        import argparse

        parser = argparse.ArgumentParser(
            description=(
                "Run the HotPotQA reward/cost/deferred summaries and report, "
                "recording failures instead of hiding them."
            )
        )
        parser.add_argument("run_dir", help="run directory on the persistent volume")
        parser.add_argument(
            "--training-exit-code",
            type=int,
            required=True,
            help="exit status of the training process (0 for success)",
        )
        return parser

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        run_dir = Path(args.run_dir)
        if not run_dir.is_dir():
            print(
                f"ERROR: run directory does not exist: {run_dir}",
                file=sys.stderr,
            )
            return 1
        processor = HotpotQaPostprocessor(
            run_dir=run_dir,
            python_executable=sys.executable,
            scripts_dir=self.scripts_dir,
        )
        try:
            result = processor.process(args.training_exit_code)
        except Exception as error:  # noqa: BLE001 - never fail silently
            print(
                f"ERROR: HotPotQA post-processing failed: {error}",
                file=sys.stderr,
            )
            try:
                with (run_dir / LOG_FILE).open("a", encoding="utf-8") as handle:
                    handle.write(
                        "ERROR: finalize_hotpotqa_run.py crashed: "
                        f"{type(error).__name__}: {error}\n"
                    )
            except OSError:
                pass
            if args.training_exit_code != 0:
                return args.training_exit_code
            return 1
        if result != 0:
            status = self._status_payload(run_dir)
            failed = ", ".join(str(name) for name in status.get("failed_steps", []))
            print(
                "ERROR: HotPotQA summaries or report failed"
                f"{': ' + failed if failed else ''}; see "
                f"{run_dir / LOG_FILE} and {run_dir / 'postprocess_status.json'}",
                file=sys.stderr,
            )
        return result

    def _status_payload(self, run_dir: Path) -> dict[str, object]:
        import json

        try:
            payload = json.loads(
                (run_dir / "postprocess_status.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return {}
        return payload if isinstance(payload, dict) else {}


if __name__ == "__main__":
    raise SystemExit(HotpotQaFinalizeCommand().run())

"""Read-only admission gate for later HotPotQA full launches."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from cygnus.adapters.hotpotqa_report import HotpotQaReportBuilder


class HotpotQaSmokeAdmission:
    """Selects an independent passing smoke without creating run artifacts."""

    def __init__(self) -> None:
        self.builder = HotpotQaReportBuilder()

    def select(
        self,
        cygnus_root: Path,
        source_revision: str,
        exclude_run: str,
        requested: Path | None = None,
    ) -> Path:
        if not source_revision or source_revision == "nogit":
            raise ValueError("current source revision is unavailable")
        if requested is not None:
            requested = requested.expanduser().resolve()
            if requested.name != "runs" or not requested.parent.name.startswith("hotpotqa-smoke-"):
                raise ValueError(
                    "HOTPOTQA_SMOKE_RUN_DIR must name an independent "
                    "hotpotqa-smoke-*/runs directory"
                )
            if requested.parent.parent.resolve() != cygnus_root.expanduser().resolve():
                raise ValueError(
                    "explicit smoke must belong to the full run persistent root; "
                    "use the same PERSISTENT_ROOT or bind its equivalent layout"
                )
        candidates = [requested] if requested is not None else self._candidates(cygnus_root)
        failures: list[str] = []
        for run_dir in candidates:
            if run_dir is None:
                continue
            try:
                if self._passes(run_dir, source_revision, exclude_run):
                    print(f"SMOKE_GATE PASS run_dir={run_dir} revision={source_revision}")
                    return run_dir
                failures.append(f"{run_dir}: smoke channel is not PASS")
            except (OSError, ValueError) as error:
                failures.append(f"{run_dir}: {error}")
        detail = "; ".join(failures[-3:]) or f"no smoke runs under {cygnus_root}"
        raise ValueError(f"no independent passing smoke for revision {source_revision}: {detail}")

    def _candidates(self, root: Path) -> list[Path]:
        if not root.is_dir():
            return []
        return sorted(
            (path for path in root.glob("hotpotqa-smoke-*/runs") if path.is_dir()),
            key=lambda path: path.parent.name,
            reverse=True,
        )

    def _passes(self, run_dir: Path, source_revision: str, exclude_run: str) -> bool:
        report = self.builder.build(run_dir)
        payload = report.as_dict()
        if report.run_name == exclude_run or not report.run_name.startswith("hotpotqa-smoke-"):
            return False
        if report.experiment_mode != "smoke":
            return False
        source = payload["sections"][0]["details"].get("source_revision", {})
        revision = source.get("run_sha") if isinstance(source, dict) else None
        if revision != source_revision:
            return False
        smoke = next(
            section for section in payload["sections"]
            if section["criterion_id"] == "smoke_channel"
        )
        return smoke["status"] == "PASS"


class HotpotQaSmokeAdmissionCommand:
    def run(self, argv: Sequence[str] | None = None) -> int:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("cygnus_root", type=Path)
        parser.add_argument("--smoke-run-dir", type=Path, default=None)
        parser.add_argument("--exclude-run", default="")
        args = parser.parse_args(argv)
        requested = args.smoke_run_dir or (
            Path(os.environ["HOTPOTQA_SMOKE_RUN_DIR"])
            if os.environ.get("HOTPOTQA_SMOKE_RUN_DIR") else None
        )
        try:
            HotpotQaSmokeAdmission().select(
                args.cygnus_root,
                os.environ.get("HOTPOTQA_SOURCE_REVISION", ""),
                args.exclude_run,
                requested,
            )
        except ValueError as error:
            print(f"SMOKE_GATE FAIL: {error}", file=sys.stderr)
            return 2
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    return HotpotQaSmokeAdmissionCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

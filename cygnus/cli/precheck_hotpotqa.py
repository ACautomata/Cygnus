"""Read-only precheck for the independent HotPotQA-Modified launcher."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Mapping, Sequence

from cygnus.adapters.hotpotqa_launch import (
    HotpotQaLaunchSettingsReader,
    HotpotQaPrecheck,
)


class HotpotQaPrecheckCommand:
    """Runs the read-only precheck from launcher environment variables."""

    def __init__(self, env: Mapping[str, str] | None = None) -> None:
        self.env = os.environ if env is None else env

    def run(self, argv: Sequence[str] | None = None) -> int:
        argparse.ArgumentParser(description=__doc__).parse_args(argv)
        try:
            settings = HotpotQaLaunchSettingsReader().read(self.env)
            report = HotpotQaPrecheck(settings).run()
        except ValueError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 2
        for check in report.checks:
            print(f"PRECHECK {check}: OK")
        print(
            "PRECHECK OK: complete HotPotQA recipe, external paths, volumes, "
            "source revision, audited patches, frozen Python environment, "
            "empty vLLM plugins, 8 GPUs and full input rows"
        )
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    return HotpotQaPrecheckCommand().run(argv)

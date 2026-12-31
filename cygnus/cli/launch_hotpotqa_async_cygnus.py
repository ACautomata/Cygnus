"""Shell-facing values derived from the inner HotPotQA experiment contract."""

from __future__ import annotations

import argparse
import shlex
import sys
from cygnus.launcher.hotpotqa_contract import HotpotQaShellContract


class HotpotQaShellContractCommand:
    def run(self, argv: list[str]) -> int:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("mode", choices=("full", "smoke"))
        args = parser.parse_args(argv)
        try:
            values = HotpotQaShellContract().defaults(args.mode)
        except ValueError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 2
        for key, value in values.items():
            print(f"{key}={shlex.quote(value)}")
        return 0


def main(argv: list[str] | None = None) -> int:
    return HotpotQaShellContractCommand().run(sys.argv[1:] if argv is None else argv)

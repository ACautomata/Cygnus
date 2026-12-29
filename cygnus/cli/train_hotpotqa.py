"""Launch the full or smoke HotPotQA async recipe. Set PLAN_ONLY=1 or PRECHECK_ONLY=1 for read-only checks."""

import argparse
import os
from typing import Sequence

from cygnus.launcher.hotpotqa import HotpotQaLauncher


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="cygnus train hotpotqa-async", description=__doc__
    ).parse_args(argv)
    return HotpotQaLauncher().run(os.environ)

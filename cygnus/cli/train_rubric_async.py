"""Launch the rubric-rlcr-async baseline."""

import argparse
import os
from typing import Sequence

from cygnus.launcher.baseline import BaselineLauncher


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="cygnus train rubric-rlcr-async",
        description="Read training settings from the environment. Set PLAN_ONLY=1 or PRECHECK_ONLY=1 for validation.",
    ).parse_args(argv)
    return BaselineLauncher("rubric-rlcr-async").run(os.environ)

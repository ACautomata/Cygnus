"""Launch the synchronous Math experiment."""

import argparse
import os
from typing import Sequence

from cygnus.launcher.rubric import RubricLauncher


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="cygnus train rubric-rlcr",
        description="Read training settings from the environment. Set PLAN_ONLY=1 or PRECHECK_ONLY=1 for validation.",
    ).parse_args(argv)
    return RubricLauncher().run(os.environ)

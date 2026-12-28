"""Check the clean verl-das deployment and pinned verl revision."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from cygnus.launcher.checkout import Checkout


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    root = os.environ.get("VERL_DAS_ROOT")
    if not root:
        print("VERL_DAS_ROOT: set VERL_DAS_ROOT", file=sys.stderr)
        return 1
    try:
        Checkout(Path(root)).check_verl()
    except subprocess.CalledProcessError as error:
        print(error.stderr.rstrip(), file=sys.stderr)
        return error.returncode
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    return 0

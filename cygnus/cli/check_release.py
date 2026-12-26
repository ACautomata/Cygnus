"""Require a clean release checkout for experiment submission."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from cygnus.launcher.checkout import Checkout


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    try:
        branch, revision = Checkout(Path.cwd()).release()
    except subprocess.CalledProcessError as error:
        print(error.stderr.rstrip(), file=sys.stderr)
        return error.returncode
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    print(f"Experiment source: {branch} {revision}")
    return 0

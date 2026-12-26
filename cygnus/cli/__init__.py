"""Cygnus command line and legacy scoring demo."""

import argparse
import sys
from typing import Sequence

from cygnus.cli import (
    build_big_math_digits,
    build_health_slice,
    build_hotpot_qa,
    fetch_paper_eval_data,
)
from cygnus.cli.demo import DemoCommand

COMMANDS = {
    "data build big-math-digits": build_big_math_digits.main,
    "data build health-slice": build_health_slice.main,
    "data build hotpotqa": build_hotpot_qa.main,
    "data fetch paper-eval": fetch_paper_eval_data.main,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or (args[0].startswith("-") and args[0] not in ("-h", "--help")):
        return DemoCommand().run(args)

    # Parse one word at a time so each command owns its flags, including --help.
    path = ""
    while path not in COMMANDS:
        prefix = f"{path} " if path else ""
        choices = sorted({
            name.removeprefix(prefix).split()[0]
            for name in COMMANDS if name.startswith(prefix)
        })
        parser = argparse.ArgumentParser(
            prog=f"cygnus {path}".rstrip(),
            description=None if path else "Without a command, score sample rollouts.",
        )
        parser.add_argument("command", choices=choices)
        path = prefix + parser.parse_args(args[:1]).command
        args = args[1:]
    return COMMANDS[path](args)

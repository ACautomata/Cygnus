"""Start, stop or wait for offline evaluation replicas."""

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from cygnus.launcher.replicas import ReplicaServer


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cygnus eval serve-replicas", description=__doc__
    )
    actions = parser.add_subparsers(required=True)
    server = ReplicaServer()
    start = actions.add_parser("start")
    start.add_argument("model")
    start.add_argument("name")
    start.add_argument("logs", type=Path)
    start.add_argument("first_port", nargs="?", default="8000")
    start.set_defaults(action=server.start)
    stop = actions.add_parser("stop")
    stop.add_argument("logs", type=Path)
    stop.set_defaults(action=server.stop)
    wait = actions.add_parser("wait")
    wait.add_argument("first_port", nargs="?", default="8000")
    wait.add_argument("replicas", nargs="?", default=os.getenv("REPLICAS") or "8")
    wait.add_argument("timeout", nargs="?", default="1200")
    wait.set_defaults(action=server.wait)
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    try:
        return action(**args)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

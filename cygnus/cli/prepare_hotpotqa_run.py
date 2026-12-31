"""Prepare, freeze, or resume one HotPotQA-Modified run directory."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Mapping, Sequence

from cygnus.adapters.hotpotqa_launch import (
    HotpotQaLaunchSettingsReader,
    HotpotQaRunPreparer,
)
from cygnus.adapters.verl_config import GrpoRecipe


class HotpotQaPrepareCommand:
    """Validates the launch record and writes it once on first launch."""

    def __init__(self, env: Mapping[str, str] | None = None) -> None:
        self.env = os.environ if env is None else env

    def run(self, argv: Sequence[str] | None = None) -> int:
        argparse.ArgumentParser(description=__doc__).parse_args(argv)
        try:
            settings = HotpotQaLaunchSettingsReader().read(self.env)
            recipe = GrpoRecipe.load(settings.recipe_path)
            prepared = HotpotQaRunPreparer(settings).prepare(recipe)
        except ValueError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 2
        layout = prepared.layout
        print(f"RUN_DIR={layout.run_dir}")
        print(f"CKPT_DIR={layout.ckpt_dir}")
        print(f"RESUMED={1 if prepared.resumed else 0}")
        print(f"RECIPE_OVERRIDES={layout.recipe_overrides}")
        print(f"LAUNCH_RECORD={layout.launch_record}")
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    return HotpotQaPrepareCommand().run(argv)

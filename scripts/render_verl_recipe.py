"""Print the GRPO paper recipe as one Hydra override per line."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from cygnus.adapters.verl_config import GrpoRecipe, PaperMathRecipe


class RecipePrinter:
    """Command that renders configs/verl/grpo.yaml for the launcher."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        recipe = GrpoRecipe.load(Path(args.recipe))
        if args.require_full_math:
            PaperMathRecipe(recipe).validate()
        for override in recipe.overrides():
            print(override)
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Render the GRPO paper recipe as Hydra overrides."
        )
        parser.add_argument("recipe")
        parser.add_argument(
            "--require-full-math",
            action="store_true",
            help="reject every deviation from the complete synchronous Math recipe",
        )
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return RecipePrinter().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

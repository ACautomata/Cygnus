"""Print a GRPO recipe, or one arm's overrides, one Hydra override per line."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from cygnus.adapters.verl_config import (
    ArmRecipeRenderer,
    GrpoRecipe,
    HotpotQaFullRecipe,
    PaperMathRecipe,
    TwoArmRecipes,
)


class RecipePrinter:
    """Command that renders a recipe for the launcher.

    With no ``--arm`` the output is the recipe's own overrides, verbatim and in
    order, which is what the main run has always rendered. With ``--arm`` the
    output is that arm's overrides: the same base lines plus the runtime
    environment overrides that select the arm's reward shape.
    """

    def run(self, argv: Sequence[str] | None = None) -> int:
        parser = self.build_parser()
        args = parser.parse_args(argv)
        if args.reward_tau is not None and args.arm != "b":
            parser.error("--reward-tau only applies to --arm b")
        recipe = GrpoRecipe.load(Path(args.recipe))
        full_modes = [
            name
            for name, enabled in (
                ("--require-full-math", args.require_full_math),
                ("--require-full-hotpotqa", args.require_full_hotpotqa),
            )
            if enabled
        ]
        if len(full_modes) > 1:
            parser.error(
                "--require-full-math and --require-full-hotpotqa are mutually exclusive"
            )
        if args.require_full_math:
            PaperMathRecipe(recipe).validate()
        if args.require_full_hotpotqa:
            HotpotQaFullRecipe(recipe).validate()
        for override in self.overrides(recipe, args):
            print(override)
        return 0

    def overrides(
        self, recipe: GrpoRecipe, args: argparse.Namespace
    ) -> list[str]:
        if args.arm is None:
            return recipe.overrides()
        arm = TwoArmRecipes().arm(args.arm)
        if args.reward_tau is not None:
            arm = replace(arm, reward_tau=args.reward_tau)
        return ArmRecipeRenderer(recipe).overrides(arm)

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Render a GRPO recipe as Hydra overrides."
        )
        parser.add_argument("recipe")
        parser.add_argument(
            "--require-full-math",
            action="store_true",
            help="reject every deviation from the complete synchronous Math recipe",
        )
        parser.add_argument(
            "--require-full-hotpotqa",
            action="store_true",
            help="reject every deviation from the complete HotPotQA-Modified recipe",
        )
        parser.add_argument(
            "--arm",
            choices=("a", "b"),
            default=None,
            help=(
                "render one validation arm instead of the plain recipe: "
                "a (paper shape) or b (bimodal shape)"
            ),
        )
        parser.add_argument(
            "--reward-tau",
            type=float,
            default=None,
            help="gate width of the bimodal arm (default 0.2); only valid with --arm b",
        )
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return RecipePrinter().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

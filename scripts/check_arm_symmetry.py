"""Record one arm's deployment, or check that two recorded arms agree.

The two-arm validation experiment of spec #89 may only differ in the reward
shape. Each launch records its own deployment to ``arm_deployment-<arm>.json``;
this command compares the record against the sibling arm's file before any
cluster work starts.

Record mode (used by the launcher)::

    check_arm_symmetry.py record --arm b --recipe configs/verl/rubric-rlcr.yaml \
        --model-path /mnt/models/x --data-dir /mnt/data/y --rollout-n 32 \
        --run-dir /runs/run

Check mode (standalone)::

    check_arm_symmetry.py check <path_a.json> <path_b.json>
    check_arm_symmetry.py check <run-dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from cygnus.adapters.verl_config import (
    ArmDeployment,
    ArmDeploymentFile,
    ArmDeploymentRecord,
    ArmSymmetryCheck,
    GrpoRecipe,
    TwoArmRecipes,
)


class ArmSymmetryCommand:
    """The command behind the launch-time arm-symmetry precheck."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        try:
            if args.command == "record":
                self.record(args)
            else:
                self.check(args)
        except ValueError as error:
            print(str(error), file=sys.stderr)
            return 2
        return 0

    def record(self, args: argparse.Namespace) -> None:
        """Persist this arm's deployment and compare it with the sibling arm.

        The first arm to launch has no sibling file yet: comparing would mean
        inventing the other arm's deployment, which proves nothing. So the
        record is validated against the recipe (the only local truth) and the
        cross-arm check is deferred until the sibling records its own file.
        """
        recipe = GrpoRecipe.load(Path(args.recipe))
        deployment = ArmDeployment.from_recipe(recipe, args.model_path, args.data_dir)
        if deployment.rollout_n != int(args.rollout_n):
            raise ValueError(
                "launcher rollout_n does not match the recipe: "
                f"launcher={int(args.rollout_n)!r}, "
                f"recipe={deployment.rollout_n!r}"
            )
        record = ArmDeploymentRecord(arm=args.arm, deployment=deployment)
        file = ArmDeploymentFile()
        run_dir = Path(args.run_dir)
        file.write(self.path_for(run_dir, args.arm), record)
        print(f"ARM DEPLOYMENT RECORDED {self.path_for(run_dir, args.arm)}")
        sibling = self.sibling_of(args.arm)
        sibling_path = self.path_for(run_dir, sibling)
        if not sibling_path.is_file():
            print(
                f"ARM PRECHECK NOTE: arm {sibling!r} is not recorded at "
                f"{sibling_path}; skipping cross-arm comparison"
            )
            return
        sibling_record = file.read(sibling_path)
        self.compare(
            {
                record.arm: record.deployment,
                sibling_record.arm: sibling_record.deployment,
            }
        )

    def check(self, args: argparse.Namespace) -> None:
        file = ArmDeploymentFile()
        if len(args.deployments) == 1 and Path(args.deployments[0]).is_dir():
            run_dir = Path(args.deployments[0])
            records = [
                file.read(self.path_for(run_dir, arm.name))
                for arm in TwoArmRecipes().arms()
            ]
        elif len(args.deployments) == 2:
            records = [file.read(Path(path)) for path in args.deployments]
        else:
            raise ValueError(
                "check needs two deployment JSON paths or one run directory"
            )
        self.compare({record.arm: record.deployment for record in records})

    def compare(self, deployments: dict[str, ArmDeployment]) -> None:
        ArmSymmetryCheck().validate(deployments, TwoArmRecipes())
        print("ARM SYMMETRY OK: both arms share one deployment")

    def path_for(self, run_dir: Path, arm: str) -> Path:
        return run_dir / f"arm_deployment-{arm}.json"

    def sibling_of(self, arm: str) -> str:
        for candidate in TwoArmRecipes().arms():
            if candidate.name != arm:
                return candidate.name
        raise ValueError(f"unknown arm {arm!r}")

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Record one arm's deployment or check two-arm symmetry."
        )
        commands = parser.add_subparsers(dest="command", required=True)
        record = commands.add_parser("record", help="write this arm's deployment file")
        record.add_argument("--arm", choices=("a", "b"), required=True)
        record.add_argument("--recipe", required=True)
        record.add_argument("--model-path", required=True)
        record.add_argument("--data-dir", required=True)
        record.add_argument("--rollout-n", required=True, type=int)
        record.add_argument("--run-dir", required=True)
        check = commands.add_parser("check", help="compare two recorded deployments")
        check.add_argument(
            "deployments",
            nargs="+",
            help="two arm deployment JSON paths, or one run directory prefix",
        )
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return ArmSymmetryCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

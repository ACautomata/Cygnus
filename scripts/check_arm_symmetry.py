"""Record one arm's deployment, or check that two recorded arms agree.

The two-arm validation experiment of spec #89 may only differ in the reward
shape. Each launch records its own deployment to ``arm_deployment-<arm>.json``;
this command compares the record against the sibling arm's file before any
cluster work starts.

The records live in one directory both arms share (the launcher's
``ARM_RECORD_DIR``), never in a run directory: the arms have distinct run
directories, so a run-directory lookup would never find the sibling.

Record mode (used by the launcher)::

    check_arm_symmetry.py record --arm b --recipe configs/verl/rubric-rlcr.yaml \
        --model-path /mnt/models/x --data-dir /mnt/data/y --rollout-n 32 \
        --record-dir /checkpoints/cygnus/arm-records \
        --reward-shape bimodal --reward-tau 0.2

Check mode (standalone)::

    check_arm_symmetry.py check <path_a.json> <path_b.json>
    check_arm_symmetry.py check <record-dir>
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
from cygnus.reward.model import RewardConfig, RewardShapeKind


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
        shape, tau = self.reward_provenance(args)
        record = ArmDeploymentRecord(
            arm=args.arm,
            deployment=deployment,
            reward_shape=shape,
            reward_tau=tau,
        )
        file = ArmDeploymentFile()
        record_dir = Path(args.record_dir)
        own_path = self.path_for(record_dir, args.arm)
        self._refuse_conflicting_record(file, own_path, record)
        sibling = self.sibling_of(args.arm)
        sibling_path = self.path_for(record_dir, sibling)
        has_sibling = sibling_path.is_file()
        if has_sibling:
            # Compare before writing: a failed precheck must not leave this
            # arm's record behind for the corrected relaunch to trip over.
            sibling_record = file.read(sibling_path)
            self.compare(
                {
                    record.arm: record.deployment,
                    sibling_record.arm: sibling_record.deployment,
                },
                announce=False,
            )
        file.write(own_path, record)
        print(f"ARM DEPLOYMENT RECORDED {own_path}")
        if not has_sibling:
            print(
                f"ARM PRECHECK NOTE: arm {sibling!r} is not recorded at "
                f"{sibling_path}; skipping cross-arm comparison"
            )
            return
        print("ARM SYMMETRY OK: both arms share one deployment")

    def reward_provenance(
        self, args: argparse.Namespace
    ) -> tuple[str, float | None]:
        """Return the recorded shape and tau, validated against the arm.

        The record carries the shape and tau so a tau scan cannot overwrite an
        earlier arm's record with a silently different experiment. The kernel
        owns the tau bounds; constructing its config here rejects a width the
        launcher would otherwise render.
        """
        shape = RewardShapeKind(args.reward_shape)
        arm = TwoArmRecipes().arm(args.arm)
        if arm.reward_shape is not shape:
            raise ValueError(
                f"arm {args.arm!r} runs the {arm.reward_shape.value!r} shape, "
                f"but --reward-shape is {shape.value!r}"
            )
        if shape is RewardShapeKind.PAPER:
            if args.reward_tau is not None:
                raise ValueError(
                    "--reward-tau only applies to --reward-shape bimodal"
                )
            return shape.value, None
        tau = (
            TwoArmRecipes.DEFAULT_TAU
            if args.reward_tau is None
            else float(args.reward_tau)
        )
        RewardConfig(reward_shape=shape, reward_tau=tau)
        return shape.value, tau

    def _refuse_conflicting_record(
        self,
        file: ArmDeploymentFile,
        path: Path,
        record: ArmDeploymentRecord,
    ) -> None:
        """Refuse to overwrite a record from another experiment.

        A resume of the same arm writes the same record and is accepted; a
        different deployment, shape, or tau means the shared directory belongs
        to another experiment (for example an earlier point of a tau scan), and
        overwriting it would erase the deployment the sibling arm was checked
        against.
        """
        if not path.is_file():
            return
        existing = file.read(path)
        if existing == record:
            return
        raise ValueError(
            f"{path} already records a different deployment for arm "
            f"{record.arm!r}: recorded shape={existing.reward_shape!r} "
            f"tau={existing.reward_tau!r}, now shape={record.reward_shape!r} "
            f"tau={record.reward_tau!r}; give each experiment its own "
            "ARM_RECORD_DIR instead of overwriting the record"
        )

    def check(self, args: argparse.Namespace) -> None:
        file = ArmDeploymentFile()
        if len(args.deployments) == 1 and Path(args.deployments[0]).is_dir():
            record_dir = Path(args.deployments[0])
            records = [
                file.read(self.path_for(record_dir, arm.name))
                for arm in TwoArmRecipes().arms()
            ]
        elif len(args.deployments) == 2:
            records = [file.read(Path(path)) for path in args.deployments]
        else:
            raise ValueError(
                "check needs two deployment JSON paths or one run directory"
            )
        self.compare({record.arm: record.deployment for record in records})

    def compare(
        self, deployments: dict[str, ArmDeployment], announce: bool = True
    ) -> None:
        ArmSymmetryCheck().validate(deployments, TwoArmRecipes())
        if announce:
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
        record.add_argument(
            "--record-dir",
            "--run-dir",
            dest="record_dir",
            required=True,
            help=(
                "shared directory holding arm_deployment-<arm>.json for both "
                "arms (--run-dir is the earlier name)"
            ),
        )
        record.add_argument(
            "--reward-shape",
            choices=("paper", "bimodal"),
            default="paper",
            help="shape this arm records (default paper)",
        )
        record.add_argument(
            "--reward-tau",
            type=float,
            default=None,
            help="gate width this arm records; only valid for bimodal",
        )
        check = commands.add_parser("check", help="compare two recorded deployments")
        check.add_argument(
            "deployments",
            nargs="+",
            help="two arm deployment JSON paths, or one record directory",
        )
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return ArmSymmetryCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

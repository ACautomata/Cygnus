"""The GRPO paper recipe as Hydra overrides for verl 0.9."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import yaml

from cygnus.reward.model import ConfidenceSource, RewardConfig, RewardShapeKind


class GrpoRecipe:
    """A validated flat mapping of verl config keys to paper values.

    ``configs/verl/grpo.yaml`` holds the paper recipe only. Run-time values
    (paths, batch-size reductions for smoke runs, total steps) are appended by
    the launcher and therefore override this recipe.
    """

    REQUIRED_KEYS = (
        "trainer.total_epochs",
        "trainer.total_training_steps",
        "data.train_batch_size",
        "data.max_prompt_length",
        "data.max_response_length",
        "data.filter_overlong_prompts",
        "data.truncation",
        "data.shuffle",
        "data.seed",
        "actor_rollout_ref.rollout.n",
        "actor_rollout_ref.rollout.temperature",
        "actor_rollout_ref.rollout.seed",
        "actor_rollout_ref.actor.optim.lr",
        "actor_rollout_ref.actor.optim.lr_scheduler_type",
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio",
        "actor_rollout_ref.actor.use_kl_loss",
        "actor_rollout_ref.actor.kl_loss_coef",
        "actor_rollout_ref.actor.entropy_coeff",
        "actor_rollout_ref.actor.loss_agg_mode",
        "actor_rollout_ref.actor.clip_ratio",
        "actor_rollout_ref.actor.ppo_mini_batch_size",
        "actor_rollout_ref.actor.ppo_epochs",
        "actor_rollout_ref.actor.data_loader_seed",
        "actor_rollout_ref.actor.fsdp_config.seed",
        "actor_rollout_ref.actor.strategy",
        "algorithm.adv_estimator",
        "algorithm.norm_adv_by_std_in_grpo",
        "algorithm.use_kl_in_reward",
        "algorithm.kl_ctrl.kl_coef",
        "+actor_rollout_ref.rollout.enable_sleep_mode",
    )

    def __init__(self, values: Mapping[str, Any]) -> None:
        self.values = dict(values)

    @classmethod
    def load(cls, path: Path) -> GrpoRecipe:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"{path}: recipe must be a YAML mapping")
        return cls(payload)

    def validate(self) -> None:
        missing = [
            key for key in self.REQUIRED_KEYS if key not in self.values
        ]
        if missing:
            raise ValueError(
                "recipe is missing required keys: " + ", ".join(missing)
            )
        for key, value in self.values.items():
            if not isinstance(value, (bool, int, float, str)):
                raise ValueError(
                    f"recipe value for {key!r} is not a scalar: {value!r}"
                )

    def overrides(self) -> list[str]:
        self.validate()
        return [
            f"{key}={self._render(value)}"
            for key, value in self.values.items()
        ]

    def _render(self, value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)


class PaperMathRecipe:
    """The exact synchronous Math contract required by the main experiment."""

    EXPECTED = {
        "trainer.total_epochs": 0.5,
        "trainer.total_training_steps": 234,
        "data.train_batch_size": 64,
        "data.max_prompt_length": 1024,
        "data.max_response_length": 4096,
        "data.filter_overlong_prompts": True,
        "data.truncation": "error",
        "data.shuffle": True,
        "data.seed": 43,
        "actor_rollout_ref.rollout.n": 32,
        "actor_rollout_ref.rollout.temperature": 0.7,
        "actor_rollout_ref.rollout.seed": 43,
        "actor_rollout_ref.actor.optim.lr": 5.0e-6,
        "actor_rollout_ref.actor.optim.lr_scheduler_type": "linear",
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio": 0.20,
        "actor_rollout_ref.actor.use_kl_loss": False,
        "actor_rollout_ref.actor.kl_loss_coef": 0.0,
        "actor_rollout_ref.actor.entropy_coeff": 0,
        "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
        "actor_rollout_ref.actor.clip_ratio": 0.2,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 64,
        "actor_rollout_ref.actor.ppo_epochs": 1,
        "actor_rollout_ref.actor.data_loader_seed": 43,
        "actor_rollout_ref.actor.fsdp_config.seed": 43,
        "actor_rollout_ref.actor.strategy": "fsdp2",
        "algorithm.adv_estimator": "grpo",
        "algorithm.norm_adv_by_std_in_grpo": False,
        "algorithm.use_kl_in_reward": False,
        "algorithm.kl_ctrl.kl_coef": 0.0,
        "+actor_rollout_ref.rollout.enable_sleep_mode": False,
    }

    def __init__(self, recipe: GrpoRecipe) -> None:
        self.recipe = recipe

    def validate(self) -> None:
        self.recipe.validate()
        mismatches = [
            f"{key}: got {self.recipe.values.get(key)!r}, expected {expected!r}"
            for key, expected in self.EXPECTED.items()
            if self.recipe.values.get(key) != expected
            or type(self.recipe.values.get(key)) is not type(expected)
        ]
        if mismatches:
            raise ValueError(
                "recipe does not match the full Math contract: "
                + "; ".join(mismatches)
            )


@dataclass(frozen=True)
class RewardArm:
    """One arm of the validation experiment: a reward shape on a readout.

    The arms of spec #89 keep the paper's text-parsed confidence source and
    differ in the reward shape alone. The B2 expected-value readout is not
    implemented in this repository and is deliberately not representable: the
    only readable confidence sources are ``ConfidenceSource`` members, so an
    arm naming B2 fails at construction instead of rendering a run that
    nothing can score.
    """

    name: str
    reward_shape: RewardShapeKind
    reward_tau: float
    confidence_source: ConfidenceSource

    def __post_init__(self) -> None:
        if not isinstance(self.reward_shape, RewardShapeKind):
            object.__setattr__(
                self,
                "reward_shape",
                RewardShapeKind(self.reward_shape),
            )
        if not isinstance(self.confidence_source, ConfidenceSource):
            object.__setattr__(
                self,
                "confidence_source",
                ConfidenceSource(self.confidence_source),
            )
        if not isinstance(self.reward_tau, float):
            object.__setattr__(self, "reward_tau", float(self.reward_tau))
        # The kernel owns the reward rules (a positive tau, and bimodal needing
        # a confidence source). Constructing its config here validates the arm
        # with the same policy instead of restating it in the adapter.
        RewardConfig(
            confidence_source=self.confidence_source,
            reward_shape=self.reward_shape,
            reward_tau=self.reward_tau,
        )


class TwoArmRecipes:
    """The two arms of spec #89: A keeps the paper run, B is bimodal.

    Both arms take their confidence from the scoring segment. A renders the
    same overrides as the main run; B adds only the shape and tau overrides.
    """

    DEFAULT_TAU = 0.2

    def __init__(self) -> None:
        self.paper_arm = RewardArm(
            name="a",
            reward_shape=RewardShapeKind.PAPER,
            reward_tau=self.DEFAULT_TAU,
            confidence_source=ConfidenceSource.SCORING_SEGMENT,
        )
        self.bimodal_arm = RewardArm(
            name="b",
            reward_shape=RewardShapeKind.BIMODAL,
            reward_tau=self.DEFAULT_TAU,
            confidence_source=ConfidenceSource.SCORING_SEGMENT,
        )

    def arms(self) -> tuple[RewardArm, ...]:
        return (self.paper_arm, self.bimodal_arm)

    def arm(self, name: str) -> RewardArm:
        for arm in self.arms():
            if arm.name == name:
                return arm
        raise ValueError(
            f"unknown arm {name!r}: expected one of "
            + ", ".join(arm.name for arm in self.arms())
        )


@dataclass(frozen=True)
class ArmDeployment:
    """The deployment quantities every arm of the experiment must share.

    The checkpoint path and the data directory are launcher inputs, not recipe
    values; the remaining quantities are read from the recipe, so an arm that
    was handed a drifted recipe shows up as a broken shared quantity rather
    than as a silent difference between runs.
    """

    model_path: str
    data_dir: str
    rollout_n: int
    temperature: float
    max_response_length: int
    total_training_steps: int
    seed: int

    @classmethod
    def from_recipe(
        cls, recipe: GrpoRecipe, model_path: str, data_dir: str
    ) -> ArmDeployment:
        recipe.validate()
        values = recipe.values
        return cls(
            model_path=model_path,
            data_dir=data_dir,
            rollout_n=values["actor_rollout_ref.rollout.n"],
            temperature=values["actor_rollout_ref.rollout.temperature"],
            max_response_length=values["data.max_response_length"],
            total_training_steps=values["trainer.total_training_steps"],
            seed=values["data.seed"],
        )

    def shared_values(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArmDeploymentRecord:
    """One arm's deployment tagged with the arm name, for on-disk comparison.

    The launcher writes this to ``arm_deployment-<arm>.json`` in a directory
    both arms share so the sibling arm's launch can compare against it. Keeping
    the arm name inside the file means a comparison never relies on the file
    name alone. The shape and tau are not shared quantities between the arms
    (they are the one allowed difference), so they are recorded for provenance
    rather than compared: they make a tau scan visible and let the launcher
    refuse to reuse a record left behind by another experiment.
    """

    arm: str
    deployment: ArmDeployment
    reward_shape: str = "paper"
    reward_tau: float | None = None

    def as_json(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "deployment": self.deployment.shared_values(),
            "reward_shape": self.reward_shape,
            "reward_tau": self.reward_tau,
        }

    @classmethod
    def from_json(cls, payload: Any) -> ArmDeploymentRecord:
        required = {"arm", "deployment"}
        optional = {"reward_shape", "reward_tau"}
        if (
            not isinstance(payload, Mapping)
            or not required <= set(payload)
            or set(payload) - (required | optional)
        ):
            raise ValueError(
                "arm deployment record must have 'arm' and 'deployment' keys "
                f"and at most {sorted(optional)} besides, got {payload!r}"
            )
        values = payload["deployment"]
        expected = {field.name for field in fields(ArmDeployment)}
        if not isinstance(values, Mapping) or set(values) != expected:
            raise ValueError(
                "arm deployment values must be exactly "
                f"{sorted(expected)}, got {values!r}"
            )
        tau = payload.get("reward_tau")
        return cls(
            arm=str(payload["arm"]),
            deployment=ArmDeployment(**values),
            reward_shape=str(payload.get("reward_shape", "paper")),
            reward_tau=None if tau is None else float(tau),
        )


class ArmDeploymentFile:
    """Reads and writes one arm's deployment record as JSON on disk."""

    def write(self, path: str | Path, record: ArmDeploymentRecord) -> None:
        Path(path).write_text(
            json.dumps(record.as_json(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def read(self, path: str | Path) -> ArmDeploymentRecord:
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            raise ValueError(f"{path}: cannot read arm deployment: {error}") from error
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}: invalid arm deployment JSON: {error}") from error
        return ArmDeploymentRecord.from_json(payload)


class ArmSymmetryCheck:
    """Refuses to start a two-arm run whose arms stopped being symmetric.

    Every arm carries the deployment it will run under. The check compares the
    shared quantities item by item and names each divergence, so a drifted
    checkpoint, dataset, or hyperparameter fails before the cluster is busy.
    """

    def validate(
        self,
        deployments: Mapping[str, ArmDeployment],
        arms: TwoArmRecipes,
    ) -> None:
        expected = [arm.name for arm in arms.arms()]
        if sorted(deployments) != sorted(expected):
            raise ValueError(
                "each arm needs exactly one deployment: got "
                f"{sorted(deployments)}, expected {sorted(expected)}"
            )
        reference_name = expected[0]
        reference = deployments[reference_name].shared_values()
        divergences = []
        for name in expected[1:]:
            for key, value in deployments[name].shared_values().items():
                if value != reference[key]:
                    divergences.append(
                        f"{key} differs between arms: "
                        f"{reference_name}={reference[key]!r}, {name}={value!r}"
                    )
        if divergences:
            raise ValueError(
                "arm symmetry is broken: " + "; ".join(divergences)
            )


class ArmRecipeRenderer:
    """Composes one arm's overrides from the shared recipe and its shape.

    The base overrides are the recipe's own, in the recipe's order, so arm A
    stays verbatim equal to the current main run and arm B differs only by the
    two appended runtime environment overrides.
    """

    SHAPE_OVERRIDE = (
        "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_SHAPE"
    )
    TAU_OVERRIDE = (
        "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_TAU"
    )

    def __init__(self, recipe: GrpoRecipe) -> None:
        self.recipe = recipe

    def overrides(self, arm: RewardArm) -> list[str]:
        overrides = self.recipe.overrides()
        overrides.append(f"{self.SHAPE_OVERRIDE}={arm.reward_shape.value}")
        if arm.reward_shape is RewardShapeKind.BIMODAL:
            # Quoted so Hydra keeps the env var a string, as every other
            # environment override in the launcher does.
            overrides.append(f'{self.TAU_OVERRIDE}="{arm.reward_tau}"')
        return overrides


HOTPOTQA_COMMON_EXPECTED: dict[str, Any] = {
    "trainer.total_epochs": 1,
    "data.max_prompt_length": 3072,
    "data.max_response_length": 1536,
    "data.filter_overlong_prompts": False,
    "data.truncation": "left",
    "data.shuffle": True,
    "data.seed": 43,
    "actor_rollout_ref.rollout.n": 32,
    "actor_rollout_ref.rollout.temperature": 0.7,
    "actor_rollout_ref.rollout.seed": 43,
    "actor_rollout_ref.rollout.calculate_log_probs": True,
    "actor_rollout_ref.actor.optim.lr": 1.0e-6,
    "actor_rollout_ref.actor.optim.lr_scheduler_type": "constant",
    "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio": 0.05,
    "actor_rollout_ref.actor.use_kl_loss": False,
    "actor_rollout_ref.actor.kl_loss_coef": 0.0,
    "actor_rollout_ref.actor.entropy_coeff": 0,
    "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
    "actor_rollout_ref.actor.clip_ratio": 0.2,
    "actor_rollout_ref.actor.ppo_epochs": 1,
    "actor_rollout_ref.actor.data_loader_seed": 43,
    "actor_rollout_ref.actor.fsdp_config.seed": 43,
    "actor_rollout_ref.actor.strategy": "fsdp2",
    "algorithm.adv_estimator": "grpo",
    "algorithm.norm_adv_by_std_in_grpo": False,
    "algorithm.use_kl_in_reward": False,
    "algorithm.kl_ctrl.kl_coef": 0.0,
    "trainer.v1.trainer_mode": "colocate_async",
    "trainer.v1.colocate_async.num_warmup_batches": 1,
    "trainer.v1.sampler.max_off_policy_threshold": 8,
    "algorithm.rollout_correction.rollout_is": "token",
    "algorithm.rollout_correction.rollout_is_threshold": 2.0,
    "algorithm.rollout_correction.rollout_is_batch_normalize": False,
    "+actor_rollout_ref.rollout.enable_sleep_mode": False,
}
HOTPOTQA_FULL_EXPECTED: dict[str, Any] = {
    **HOTPOTQA_COMMON_EXPECTED,
    "trainer.total_training_steps": 312,
    "data.train_batch_size": 64,
    "actor_rollout_ref.actor.ppo_mini_batch_size": 64,
}
HOTPOTQA_SMOKE_EXPECTED: dict[str, Any] = {
    **HOTPOTQA_COMMON_EXPECTED,
    "trainer.total_training_steps": 4,
    "data.train_batch_size": 2,
    "actor_rollout_ref.actor.ppo_mini_batch_size": 2,
}
HOTPOTQA_MINIMUM_VALUES: dict[str, int] = {
    "actor_rollout_ref.rollout.max_model_len": 7168,
}


class ExactRecipeContract:
    """Checks one recipe against exact scalar values, types, and minimums."""

    def __init__(
        self,
        label: str,
        expected: Mapping[str, Any],
        minimum_values: Mapping[str, int] | None = None,
        reject_undeclared: bool = False,
    ) -> None:
        self.label = label
        self.expected = dict(expected)
        self.minimum_values = dict(minimum_values or {})
        self.reject_undeclared = reject_undeclared

    def validate(self, recipe: GrpoRecipe) -> None:
        recipe.validate()
        values = recipe.values
        allowed = set(self.expected) | set(self.minimum_values)
        mismatches: list[str] = []
        for key, expected in self.expected.items():
            if key not in values:
                mismatches.append(f"{key}: missing, expected {expected!r}")
                continue
            actual = values[key]
            if type(actual) is not type(expected) or actual != expected:
                mismatches.append(
                    f"{key}: got {actual!r} ({type(actual).__name__}), "
                    f"expected {expected!r} ({type(expected).__name__})"
                )
        for key, minimum in self.minimum_values.items():
            if key not in values:
                mismatches.append(
                    f"{key}: missing, expected integer >= {minimum!r}"
                )
                continue
            actual = values[key]
            if (
                type(actual) is not int
                or isinstance(actual, bool)
                or actual < minimum
            ):
                mismatches.append(
                    f"{key}: got {actual!r} ({type(actual).__name__}), "
                    f"expected integer >= {minimum!r}"
                )
        if self.reject_undeclared:
            for key in sorted(set(values) - allowed):
                mismatches.append(
                    f"{key}: undeclared key is not part of the {self.label}"
                )
        if mismatches:
            raise ValueError(
                f"recipe does not match the {self.label}: "
                + "; ".join(mismatches)
            )


class HotpotQaFullRecipe:
    """The exact 312-step HotPotQA-Modified asynchronous contract."""

    EXPECTED = HOTPOTQA_FULL_EXPECTED
    MINIMUM_VALUES = HOTPOTQA_MINIMUM_VALUES
    LABEL = "full HotPotQA contract"

    def __init__(self, recipe: GrpoRecipe) -> None:
        self.recipe = recipe
        self.contract = ExactRecipeContract(
            self.LABEL,
            self.EXPECTED,
            self.MINIMUM_VALUES,
            reject_undeclared=True,
        )

    def validate(self) -> None:
        self.contract.validate(self.recipe)


class HotpotQaSmokeRecipe:
    """The fixed 4-step smoke scale of the HotPotQA contract."""

    EXPECTED = HOTPOTQA_SMOKE_EXPECTED
    MINIMUM_VALUES = HOTPOTQA_MINIMUM_VALUES
    LABEL = "smoke HotPotQA contract"

    def __init__(self, recipe: GrpoRecipe) -> None:
        self.recipe = recipe
        self.contract = ExactRecipeContract(
            self.LABEL,
            self.EXPECTED,
            self.MINIMUM_VALUES,
            reject_undeclared=True,
        )

    def validate(self) -> None:
        self.contract.validate(self.recipe)

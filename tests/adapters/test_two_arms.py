"""Two-arm recipes: A keeps the paper shape, B switches to bimodal.

The two arms are the validation experiment of spec #89. They must share the
base checkpoint, the data, and every hyperparameter; only the reward shape may
differ. These tests drive the recipe objects and the render script the way the
launcher does.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cygnus.adapters.verl_config import (
    ArmDeployment,
    ArmRecipeRenderer,
    ArmSymmetryCheck,
    GrpoRecipe,
    RewardArm,
    TwoArmRecipes,
)
from cygnus.reward.model import ConfidenceSource, RewardShapeKind
import unittest

ROOT = Path(__file__).resolve().parents[2]
RECIPE_PATH = ROOT / "configs" / "verl" / "rubric-rlcr.yaml"
SHAPE_OVERRIDE = (
    "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_SHAPE"
)
TAU_OVERRIDE = "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_TAU"


class RenderedRecipe:
    """Runs cygnus train recipe and keeps its output."""

    def __init__(self, *options: str) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-m", "cygnus.cli", "train", "recipe",
                str(RECIPE_PATH),
                *options,
            ],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )
        self.returncode = result.returncode
        self.stdout = result.stdout
        self.stderr = result.stderr
        self.lines = result.stdout.splitlines()


class TwoArmsScenario:
    def shared_deployment(self) -> ArmDeployment:
        return ArmDeployment(
            model_path="/mnt/models/qwen2.5-math-7b",
            data_dir="/mnt/data/big-math-digits-tabc",
            rollout_n=32,
            temperature=0.7,
            max_response_length=4096,
            total_training_steps=234,
            seed=43,
        )


scenario = TwoArmsScenario()


class TestTwoArms(unittest.TestCase):
    def test_the_two_arms_select_the_paper_and_the_bimodal_shape(self):
        arms = TwoArmRecipes()

        assert [arm.name for arm in arms.arms()] == ["a", "b"]
        assert arms.paper_arm.reward_shape is RewardShapeKind.PAPER
        assert arms.bimodal_arm.reward_shape is RewardShapeKind.BIMODAL

    def test_the_two_arms_differ_only_in_the_reward_shape(self):
        paper, bimodal = TwoArmRecipes().arms()

        assert dataclasses.replace(
            paper, name=bimodal.name, reward_shape=bimodal.reward_shape
        ) == bimodal
        assert paper.reward_shape is not bimodal.reward_shape

    def test_both_arms_take_confidence_from_the_scoring_segment(self):
        for arm in TwoArmRecipes().arms():
            assert arm.confidence_source is ConfidenceSource.SCORING_SEGMENT

    def test_the_bimodal_arm_needs_a_confidence_source(self):
        with pytest.raises(ValueError, match="confidence"):
            RewardArm(
                name="b",
                reward_shape=RewardShapeKind.BIMODAL,
                reward_tau=0.2,
                confidence_source=ConfidenceSource.NONE,
            )

    def test_an_arm_cannot_be_built_on_the_b2_readout(self):
        with pytest.raises(ValueError):
            RewardArm(
                name="c",
                reward_shape=RewardShapeKind.PAPER,
                reward_tau=0.2,
                confidence_source="b2",
            )

    def test_the_arm_overrides_keep_the_shared_recipe_verbatim(self):
        recipe = GrpoRecipe.load(RECIPE_PATH)
        renderer = ArmRecipeRenderer(recipe)

        for arm in TwoArmRecipes().arms():
            overrides = renderer.overrides(arm)
            assert overrides[: len(recipe.overrides())] == recipe.overrides()

    def test_arm_a_only_adds_the_paper_shape_override(self):
        recipe = GrpoRecipe.load(RECIPE_PATH)
        renderer = ArmRecipeRenderer(recipe)

        assert renderer.overrides(TwoArmRecipes().paper_arm) == (
            recipe.overrides() + [f"{SHAPE_OVERRIDE}=paper"]
        )

    def test_arm_b_adds_the_bimodal_shape_and_the_default_tau(self):
        recipe = GrpoRecipe.load(RECIPE_PATH)
        renderer = ArmRecipeRenderer(recipe)

        assert renderer.overrides(TwoArmRecipes().bimodal_arm) == (
            recipe.overrides()
            + [f"{SHAPE_OVERRIDE}=bimodal", f'{TAU_OVERRIDE}="0.2"']
        )

    def test_neither_arm_renders_a_logprobs_or_an_expected_value_switch(self):
        renderer = ArmRecipeRenderer(GrpoRecipe.load(RECIPE_PATH))
        rendered = "\n".join(
            override
            for arm in TwoArmRecipes().arms()
            for override in renderer.overrides(arm)
        ).lower()

        for forbidden in ("log_probs", "logprobs", "b2", "expectation", "expected"):
            assert forbidden not in rendered

    def test_the_symmetry_check_accepts_two_arms_sharing_one_deployment(self):
        deployment = scenario.shared_deployment()

        ArmSymmetryCheck().validate(
            {arm.name: deployment for arm in TwoArmRecipes().arms()},
            TwoArmRecipes(),
        )

    def test_the_symmetry_check_requires_a_deployment_for_each_arm(self):
        with pytest.raises(ValueError, match="b"):
            ArmSymmetryCheck().validate(
                {"a": scenario.shared_deployment()}, TwoArmRecipes()
            )

    def test_the_symmetry_check_names_the_item_that_diverged(self):
        for field, diverging in [
            ("model_path", "/mnt/models/qwen2.5-math-72b"),
            ("data_dir", "/mnt/data/other-split"),
            ("rollout_n", 16),
            ("temperature", 0.8),
            ("max_response_length", 2048),
            ("total_training_steps", 120),
            ("seed", 44),
            ]:
            with self.subTest(field=field, diverging=diverging):
                shared = scenario.shared_deployment()
                deployments = {
                    "a": shared,
                    "b": dataclasses.replace(shared, **{field: diverging}),
                }

                with pytest.raises(ValueError) as caught:
                    ArmSymmetryCheck().validate(deployments, TwoArmRecipes())

                message = str(caught.value)
                assert field in message
                assert str(getattr(shared, field)) in message
                assert str(diverging) in message

    def test_the_default_deployment_reads_the_shared_recipe_numbers(self):
        deployment = ArmDeployment.from_recipe(
            GrpoRecipe.load(RECIPE_PATH),
            model_path="/mnt/models/qwen2.5-math-7b",
            data_dir="/mnt/data/big-math-digits-tabc",
        )

        assert deployment.rollout_n == 32
        assert deployment.temperature == 0.7
        assert deployment.max_response_length == 4096
        assert deployment.total_training_steps == 234
        assert deployment.seed == 43

    def test_the_default_render_is_the_shared_recipe_and_nothing_else(self):
        default = RenderedRecipe()

        assert default.returncode == 0, default.stderr
        assert default.lines == GrpoRecipe.load(RECIPE_PATH).overrides()
        assert len(default.lines) == 30
        assert default.lines[-1] == "+actor_rollout_ref.rollout.enable_sleep_mode=false"
        assert not any(line.startswith(SHAPE_OVERRIDE) for line in default.lines)

    def test_the_arm_a_render_is_the_default_plus_the_paper_shape(self):
        arm_a = RenderedRecipe("--arm", "a")

        assert arm_a.returncode == 0, arm_a.stderr
        assert arm_a.lines == RenderedRecipe().lines + [f"{SHAPE_OVERRIDE}=paper"]

    def test_the_arm_b_render_is_the_default_plus_the_bimodal_shape_and_tau(self):
        arm_b = RenderedRecipe("--arm", "b")

        assert arm_b.returncode == 0, arm_b.stderr
        assert arm_b.lines == RenderedRecipe().lines + [
            f"{SHAPE_OVERRIDE}=bimodal",
            f'{TAU_OVERRIDE}="0.2"',
        ]

    def test_the_arm_b_render_accepts_a_tau_scan(self):
        arm_b = RenderedRecipe("--arm", "b", "--reward-tau", "0.3")

        assert arm_b.returncode == 0, arm_b.stderr
        assert arm_b.lines[-1] == f'{TAU_OVERRIDE}="0.3"'

    def test_the_render_rejects_an_unknown_arm(self):
        result = RenderedRecipe("--arm", "c")

        assert result.returncode != 0
        assert "c" in result.stderr

    def test_the_render_rejects_a_tau_for_the_paper_arm(self):
        result = RenderedRecipe("--arm", "a", "--reward-tau", "0.3")

        assert result.returncode != 0
        assert "--reward-tau" in result.stderr

"""The explicit rubric-rlcr-st arm configuration, launcher, and provenance."""

import tempfile
import unittest
import os
import subprocess
import sys
from pathlib import Path

import yaml

from cygnus.adapters.verl_config import GrpoRecipe, PaperMathRecipe
from cygnus.reward.reflective import ReflectiveRubric

ROOT = Path(__file__).resolve().parents[2]


class TestScoringArmLauncher(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_rubric_rlcr_st_recipe_keeps_the_grpo_training_recipe(self):
        grpo = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")
        recipe = GrpoRecipe.load(ROOT / "configs" / "verl" / "rubric-rlcr-st.yaml")

        recipe.validate()
        PaperMathRecipe(recipe).validate()
        assert recipe.values == grpo.values

    def test_scoring_training_agent_loop_config_targets_the_new_loop(self):
        payload = yaml.safe_load(
            (ROOT / "configs" / "verl" / "scoring_training_agent_loop.yaml").read_text(
                encoding="utf-8"
            )
        )

        assert isinstance(payload, list)
        assert len(payload) == 1
        entry = payload[0]
        assert entry["name"] == "scoring_training_agent"
        assert (
            entry["_target_"]
            == "cygnus.adapters.scoring_training_loop.ScoringTrainingAgentLoop"
        )
        assert entry["scoring_max_tokens"] == 2048

    def test_provenance_command_prints_arm_rubric_hash_sampling_and_weight(self):
        result = subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "train", "provenance"],
            cwd=ROOT,
            env={
                **os.environ,
                "PYTHONPATH": str(ROOT),
                "CYGNUS_SCORING_ARM": "rubric-rlcr-st",
                "CYGNUS_REWARD_SHAPE": "paper",
                "CYGNUS_CONFIDENCE_SOURCE": "scoring_segment",
            },
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 0, result.stderr
        values = dict(line.split("=", 1) for line in result.stdout.splitlines() if line)
        assert values["arm"] == "rubric-rlcr-st"
        assert values["rubric_version"] == ReflectiveRubric.VERSION
        assert values["prompt_hash"] == ReflectiveRubric().template_hash()
        assert values["scoring_temperature"] == "0.7"
        assert values["scoring_top_p"] == "1.0"
        assert values["scoring_loss_weight"] == "1.0"

    def test_provenance_command_rejects_bimodal_and_deferred_scoring(self):
        for env in (
            {"CYGNUS_REWARD_SHAPE": "bimodal"},
            {"CYGNUS_DEFERRED_SCORING": "1"},
        ):
            result = subprocess.run(
                [sys.executable, "-m", "cygnus.cli", "train", "provenance"],
                cwd=ROOT,
                env={**os.environ, "PYTHONPATH": str(ROOT), **env},
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode == 2
            assert result.stderr

    def test_an_unknown_scoring_arm_is_rejected_before_any_path_check(self):
        tmp_path = self._tmp_path
        result = ScoringArmLauncherFixture().run_sync(tmp_path, SCORING_ARM="c")

        assert result.returncode == 2
        assert "SCORING_ARM must be rubric-rlcr-st" in result.stderr
        assert not list(tmp_path.iterdir())

    def test_the_st_arm_rejects_the_bimodal_reward_arm(self):
        tmp_path = self._tmp_path
        result = ScoringArmLauncherFixture().run_sync(
            tmp_path,
            SCORING_ARM="rubric-rlcr-st",
            REWARD_ARM="b",
            REWARD_TAU="0.2",
            ARM_RECORD_DIR=str(tmp_path / "checkpoints" / "arm-records"),
        )

        assert result.returncode == 2
        assert "bimodal" in result.stderr
        assert not list(tmp_path.iterdir())

    def test_the_st_arm_rejects_deferred_scoring(self):
        tmp_path = self._tmp_path
        result = ScoringArmLauncherFixture().run_sync(
            tmp_path,
            SCORING_ARM="rubric-rlcr-st",
            CYGNUS_DEFERRED_SCORING="1",
        )

        assert result.returncode == 2
        assert "synchronous" in result.stderr
        assert not list(tmp_path.iterdir())

    def test_the_st_arm_passes_provenance_validation_before_path_checks(self):
        tmp_path = self._tmp_path
        result = ScoringArmLauncherFixture().run_sync(
            tmp_path, SCORING_ARM="rubric-rlcr-st"
        )

        assert result.returncode == 2
        assert "model path is not readable" in result.stderr
        assert "provenance validation failed" not in result.stderr
        assert not list(tmp_path.iterdir())

    def test_the_old_arm_rejects_an_ambient_manager_class(self):
        tmp_path = self._tmp_path
        result = ScoringArmLauncherFixture().run_sync(
            tmp_path, AGENT_LOOP_MANAGER_CLASS="evil.Manager"
        )

        assert result.returncode == 2
        assert "AGENT_LOOP_MANAGER_CLASS" in result.stderr
        assert not list(tmp_path.iterdir())

    def test_the_st_arm_rejects_the_old_arm_manager_class(self):
        tmp_path = self._tmp_path
        result = ScoringArmLauncherFixture().run_sync(
            tmp_path,
            SCORING_ARM="rubric-rlcr-st",
            AGENT_LOOP_MANAGER_CLASS="cygnus.adapters.health.HealthAgentLoopManager",
        )

        assert result.returncode == 2
        assert "AGENT_LOOP_MANAGER_CLASS" in result.stderr
        assert not list(tmp_path.iterdir())

    def test_the_old_arm_rejects_the_dual_segment_manager_class(self):
        tmp_path = self._tmp_path
        result = ScoringArmLauncherFixture().run_sync(
            tmp_path,
            AGENT_LOOP_MANAGER_CLASS=(
                "cygnus.adapters.dual_segment_training.DualSegmentAgentLoopManager"
            ),
        )

        assert result.returncode == 2
        assert "AGENT_LOOP_MANAGER_CLASS" in result.stderr
        assert not list(tmp_path.iterdir())

    def test_the_st_arm_provenance_ignores_ambient_provenance_values(self):
        tmp_path = self._tmp_path
        result = ScoringArmLauncherFixture().run_sync(
            tmp_path,
            SCORING_ARM="rubric-rlcr-st",
            CYGNUS_SCORING_PROMPT_HASH="stale-hash",
            CYGNUS_RUBRIC_VERSION="stale-version",
            CYGNUS_REWARD_SHAPE="bimodal",
        )

        assert result.returncode == 2
        assert "model path is not readable" in result.stderr
        assert "provenance validation failed" not in result.stderr
        assert not list(tmp_path.iterdir())


class ScoringArmLauncherFixture:
    """Deterministic construction for this module's external-contract tests."""

    def launcher_env(self, tmp_path, **overrides):
        base = Path("/var/tmp/cygnus-launcher-nonexistent") / str(abs(hash(tmp_path)))
        values = {
            "PYTHON_BIN": sys.executable,
            "MODEL_PATH": str(base / "model"),
            "DATA_DIR": str(base / "data"),
            "HEALTH_SLICE_PATH": str(base / "health.jsonl"),
            "CKPT_ROOT": str(base / "checkpoints"),
            "RUBRIC_LOG_TEE": "0",
        }
        values.update(overrides)
        return {**os.environ, **values}

    def run_sync(self, tmp_path, **overrides):
        return subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "train", "rubric-rlcr"],
            env=ScoringArmLauncherFixture().launcher_env(tmp_path, **overrides),
            capture_output=True,
            text=True,
            check=False,
        )


class TestScoringArmLauncher2(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_the_old_arm_clears_st_environment_before_selecting_its_recipe(self):
        tmp_path = self._tmp_path
        result = ScoringArmLauncherFixture().run_sync(
            tmp_path,
            CYGNUS_SCORING_ARM="rubric-rlcr-st",
            CYGNUS_SEGMENT_LOSS_MODE="joint_token_mean",
            CYGNUS_SCORING_LOSS_WEIGHT="9",
            CYGNUS_RUBRIC_VERSION="stale",
            CYGNUS_SCORING_PROMPT_HASH="stale",
            CYGNUS_SCORING_TEMPERATURE="9",
            CYGNUS_SCORING_TOP_P="0",
            CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR=str(tmp_path / "stale"),
        )

        assert result.returncode == 2
        assert "model path is not readable" in result.stderr
        assert "provenance validation failed" not in result.stderr

    def test_full_mode_rejects_an_ambient_gradient_pilot_before_path_checks(self):
        tmp_path = self._tmp_path
        result = ScoringArmLauncherFixture().run_sync(
            tmp_path,
            SCORING_ARM="rubric-rlcr-st",
            CYGNUS_ST_GRADIENT_PILOT="1",
        )

        assert result.returncode == 2
        assert "CYGNUS_ST_GRADIENT_PILOT" in result.stderr
        assert not list(tmp_path.iterdir())

    def test_pilot_mode_is_only_for_the_st_arm_before_path_checks(self):
        tmp_path = self._tmp_path
        result = ScoringArmLauncherFixture().run_sync(
            tmp_path,
            EXPERIMENT_MODE="st-pilot",
        )

        assert result.returncode == 2
        assert "st-pilot" in result.stderr
        assert not list(tmp_path.iterdir())

    def test_pilot_mode_rejects_a_second_training_step_before_path_checks(self):
        tmp_path = self._tmp_path
        result = ScoringArmLauncherFixture().run_sync(
            tmp_path,
            SCORING_ARM="rubric-rlcr-st",
            EXPERIMENT_MODE="st-pilot",
            TOTAL_STEPS="2",
        )

        assert result.returncode == 2
        assert "one shared actor update" in result.stderr
        assert not list(tmp_path.iterdir())

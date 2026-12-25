"""The explicit rubric-rlcr-st arm configuration, launcher, and provenance."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from cygnus.adapters.verl_config import GrpoRecipe, PaperMathRecipe
from cygnus.reward.reflective import ReflectiveRubric

ROOT = Path(__file__).resolve().parents[2]
SYNC_LAUNCHER = ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh"
ASYNC_LAUNCHER = ROOT / "scripts" / "launch_rubric_rlcr_async_cygnus.sh"
PROVENANCE = ROOT / "scripts" / "scoring_arm_provenance.py"


def test_rubric_rlcr_st_recipe_keeps_the_grpo_training_recipe():
    grpo = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")
    recipe = GrpoRecipe.load(ROOT / "configs" / "verl" / "rubric-rlcr-st.yaml")

    recipe.validate()
    PaperMathRecipe(recipe).validate()
    assert recipe.values == grpo.values


def test_scoring_training_agent_loop_config_targets_the_new_loop():
    payload = yaml.safe_load(
        (
            ROOT / "configs" / "verl" / "scoring_training_agent_loop.yaml"
        ).read_text(encoding="utf-8")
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


def test_provenance_command_prints_arm_rubric_hash_sampling_and_weight():
    result = subprocess.run(
        [sys.executable, str(PROVENANCE)],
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
    values = dict(
        line.split("=", 1) for line in result.stdout.splitlines() if line
    )
    assert values["arm"] == "rubric-rlcr-st"
    assert values["rubric_version"] == ReflectiveRubric.VERSION
    assert values["prompt_hash"] == ReflectiveRubric().template_hash()
    assert values["scoring_temperature"] == "0.7"
    assert values["scoring_top_p"] == "1.0"
    assert values["scoring_loss_weight"] == "1.0"


def test_provenance_command_rejects_bimodal_and_deferred_scoring():
    for env in (
        {"CYGNUS_REWARD_SHAPE": "bimodal"},
        {"CYGNUS_DEFERRED_SCORING": "1"},
    ):
        result = subprocess.run(
            [sys.executable, str(PROVENANCE)],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT), **env},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 2
        assert result.stderr






def test_an_unknown_scoring_arm_is_rejected_before_any_path_check(tmp_path):
    result = ScoringArmLauncherFixture().run_sync(tmp_path, SCORING_ARM="c")

    assert result.returncode == 2
    assert "SCORING_ARM must be rubric-rlcr-st" in result.stderr
    assert not list(tmp_path.iterdir())


def test_the_st_arm_rejects_the_bimodal_reward_arm(tmp_path):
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


def test_the_st_arm_rejects_deferred_scoring(tmp_path):
    result = ScoringArmLauncherFixture().run_sync(
        tmp_path,
        SCORING_ARM="rubric-rlcr-st",
        CYGNUS_DEFERRED_SCORING="1",
    )

    assert result.returncode == 2
    assert "synchronous" in result.stderr
    assert not list(tmp_path.iterdir())


def test_the_st_arm_passes_provenance_validation_before_path_checks(tmp_path):
    result = ScoringArmLauncherFixture().run_sync(tmp_path, SCORING_ARM="rubric-rlcr-st")

    assert result.returncode == 2
    assert "model path is not readable" in result.stderr
    assert "provenance validation failed" not in result.stderr
    assert not list(tmp_path.iterdir())


def test_the_sync_launcher_selects_the_st_arm_explicitly():
    text = SYNC_LAUNCHER.read_text(encoding="utf-8")

    assert "SCORING_ARM=${SCORING_ARM:-}" in text
    assert "configs/verl/rubric-rlcr-st.yaml" in text
    assert "configs/verl/scoring_training_agent_loop.yaml" in text
    assert "scoring_training_agent" in text
    assert 'SCORING_ARM}" == "rubric-rlcr-st"' in text
    assert 'REWARD_ARM}" == "b"' in text
    assert "bimodal" in text
    assert "CYGNUS_DEFERRED_SCORING" in text
    assert "scoring_arm_provenance.py" in text


def test_the_sync_launcher_records_the_st_arm_provenance():
    text = SYNC_LAUNCHER.read_text(encoding="utf-8")

    assert 'export CYGNUS_SCORING_ARM="${SCORING_ARM}"' in text
    assert 'export CYGNUS_RUBRIC_VERSION="${RUBRIC_VERSION}"' in text
    assert 'export CYGNUS_SCORING_PROMPT_HASH="${SCORING_PROMPT_HASH}"' in text
    assert (
        'export CYGNUS_SCORING_TEMPERATURE="${SCORING_TEMPERATURE}"' in text
    )
    assert 'export CYGNUS_SCORING_TOP_P="${SCORING_TOP_P}"' in text
    assert 'export CYGNUS_SCORING_LOSS_WEIGHT="${SCORING_LOSS_WEIGHT}"' in text
    assert "SCORING_ARM=${SCORING_ARM}" in text
    assert "scoring_arm=${SCORING_ARM}" in text
    assert "rubric_version=${RUBRIC_VERSION}" in text
    assert "scoring_prompt_hash=${SCORING_PROMPT_HASH}" in text
    assert "scoring_temperature=${SCORING_TEMPERATURE}" in text
    assert "scoring_top_p=${SCORING_TOP_P}" in text
    assert "scoring_loss_weight=${SCORING_LOSS_WEIGHT}" in text
    assert (
        "env_vars.CYGNUS_SCORING_ARM=" in text
    )
    assert "env_vars.CYGNUS_RUBRIC_VERSION=" in text
    assert "env_vars.CYGNUS_SCORING_PROMPT_HASH=" in text
    assert "env_vars.CYGNUS_SCORING_LOSS_WEIGHT=" in text
    assert "env_vars.CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR=" in text
    assert 'export CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR="${DIAG_DIR}"' in text
    assert "SEGMENT_LOSS_INTEGRATION=pilot_validation_required" in text
    assert "segment_loss_integration=pilot_validation_required" in text


def test_the_sync_launcher_pins_the_manager_class_per_arm():
    text = SYNC_LAUNCHER.read_text(encoding="utf-8")

    assert (
        "AGENT_LOOP_MANAGER_CLASS=${AGENT_LOOP_MANAGER_CLASS:-"
        "cygnus.adapters.dual_segment_training.DualSegmentAgentLoopManager}"
        in text
    )
    assert (
        "AGENT_LOOP_MANAGER_CLASS=${AGENT_LOOP_MANAGER_CLASS:-"
        "cygnus.adapters.health.HealthAgentLoopManager}"
        in text
    )
    assert (
        '+actor_rollout_ref.rollout.agent.agent_loop_manager_class='
        '"${AGENT_LOOP_MANAGER_CLASS}"' in text
    )
    # The full-mode wiring check rejects any other manager class per arm.
    assert (
        '"${AGENT_LOOP_MANAGER_CLASS}" != '
        '"cygnus.adapters.dual_segment_training.DualSegmentAgentLoopManager"'
        in text
    )
    assert (
        '"${AGENT_LOOP_MANAGER_CLASS}" != '
        '"cygnus.adapters.health.HealthAgentLoopManager"'
        in text
    )
    # The manager class is recorded and frozen for resume consistency.
    assert "AGENT_LOOP_MANAGER_CLASS=${AGENT_LOOP_MANAGER_CLASS}" in text
    assert 'FROZEN_MANAGER_CLASS=$(sed -n "s/^AGENT_LOOP_MANAGER_CLASS=//p"' in text
    assert (
        r'sed -i "s|^AGENT_LOOP_MANAGER_CLASS=.*|'
        r'AGENT_LOOP_MANAGER_CLASS=\"${AGENT_LOOP_MANAGER_CLASS}\"|"'
        in text
    )


def test_the_old_arm_rejects_an_ambient_manager_class(tmp_path):
    result = ScoringArmLauncherFixture().run_sync(tmp_path, AGENT_LOOP_MANAGER_CLASS="evil.Manager")

    assert result.returncode == 2
    assert "AGENT_LOOP_MANAGER_CLASS" in result.stderr
    assert not list(tmp_path.iterdir())


def test_the_st_arm_rejects_the_old_arm_manager_class(tmp_path):
    result = ScoringArmLauncherFixture().run_sync(
        tmp_path,
        SCORING_ARM="rubric-rlcr-st",
        AGENT_LOOP_MANAGER_CLASS="cygnus.adapters.health.HealthAgentLoopManager",
    )

    assert result.returncode == 2
    assert "AGENT_LOOP_MANAGER_CLASS" in result.stderr
    assert not list(tmp_path.iterdir())


def test_the_old_arm_rejects_the_dual_segment_manager_class(tmp_path):
    result = ScoringArmLauncherFixture().run_sync(
        tmp_path,
        AGENT_LOOP_MANAGER_CLASS=(
            "cygnus.adapters.dual_segment_training.DualSegmentAgentLoopManager"
        ),
    )

    assert result.returncode == 2
    assert "AGENT_LOOP_MANAGER_CLASS" in result.stderr
    assert not list(tmp_path.iterdir())



def test_the_st_dependency_precheck_imports_the_selected_agent_loop():
    text = SYNC_LAUNCHER.read_text(encoding="utf-8")

    assert "import cygnus.adapters.scoring_training_loop" in text
    assert "ST_MODULE_IMPORT" in text
    precheck = text.index("ST_MODULE_IMPORT=")
    gpu_check = text.index("torch.cuda.device_count() != 8")
    assert precheck < gpu_check


def test_the_st_arm_doubles_the_ppo_mini_batch_for_one_optimizer_step():
    text = SYNC_LAUNCHER.read_text(encoding="utf-8")

    # verl multiplies ppo_mini_batch_size by rollout.n; the st arm's rows
    # double (2048 -> 4096), so the mini batch doubles to keep one optimizer
    # step per global step like the old arm.
    assert "PPO_MINI_BATCH_SIZE=$((MINI_BATCH * 2))" in text
    assert "PPO_MINI_BATCH_SIZE=${MINI_BATCH}" in text
    assert (
        'actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}"'
        in text
    )
    assert '"${PPO_MINI_BATCH_SIZE}" != "128"' in text
    assert '"${PPO_MINI_BATCH_SIZE}" != "64"' in text
    assert "PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE}" in text
    assert "ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}" in text
    assert 'FROZEN_MINI_BATCH=$(sed -n "s/^PPO_MINI_BATCH_SIZE=//p"' in text


def test_the_st_arm_provenance_ignores_ambient_provenance_values(tmp_path):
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


def test_the_sync_launcher_keeps_the_old_arm_defaults():
    text = SYNC_LAUNCHER.read_text(encoding="utf-8")

    assert (
        "RECIPE_PATH=${RECIPE_PATH:-${REPO_ROOT}/configs/verl/rubric-rlcr.yaml}"
        in text
    )
    assert (
        "AGENT_LOOP_CONFIG=${AGENT_LOOP_CONFIG:-${REPO_ROOT}/configs/verl/"
        "rubric_agent_loop.yaml}" in text
    )
    assert "DEFAULT_AGENT_LOOP=${DEFAULT_AGENT_LOOP:-rubric_agent}" in text


def test_the_async_launcher_rejects_the_st_arm(tmp_path):
    result = subprocess.run(
        ["bash", str(ASYNC_LAUNCHER)],
        env={
            **os.environ,
            "SCORING_ARM": "rubric-rlcr-st",
            "PROJECT_ROOT": str(tmp_path),
            "RUN_NAME": "st-async",
            "RUBRIC_LOG_TEE": "0",
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "synchronous" in result.stderr
    assert not (tmp_path / "runs" / "st-async").exists()


class ScoringArmLauncherFixture:
    """Deterministic construction for this module's external-contract tests."""

    def launcher_env(self, tmp_path, **overrides):
        base = Path("/var/tmp/cygnus-launcher-nonexistent") / str(
            abs(hash(tmp_path))
        )
        values = {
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
            ["bash", str(SYNC_LAUNCHER)],
            env=ScoringArmLauncherFixture().launcher_env(tmp_path, **overrides),
            capture_output=True,
            text=True,
            check=False,
        )


def test_the_old_arm_clears_st_environment_before_selecting_its_recipe(tmp_path):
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
    text = SYNC_LAUNCHER.read_text(encoding="utf-8")
    reset = text.index("unset CYGNUS_SCORING_ARM CYGNUS_RUBRIC_VERSION")
    selection = text.index('if [[ "${SCORING_ARM}" == "rubric-rlcr-st" ]]')
    assert reset < selection


def test_frozen_launcher_can_replace_the_indented_manager_assignment(tmp_path):
    text = SYNC_LAUNCHER.read_text(encoding="utf-8")
    pattern = r'sed -i "s|^AGENT_LOOP_MANAGER_CLASS=.*|AGENT_LOOP_MANAGER_CLASS=\"${AGENT_LOOP_MANAGER_CLASS}\"|"'
    assert pattern in text
    assert "    AGENT_LOOP_MANAGER_CLASS=${AGENT_LOOP_MANAGER_CLASS:-" not in text


def test_the_st_pilot_mode_is_explicit_and_keeps_the_real_deployment_checks():
    text = SYNC_LAUNCHER.read_text(encoding="utf-8")

    assert 'EXPERIMENT_MODE=full\n    TOTAL_STEPS=${TOTAL_STEPS:-234}' not in text
    assert 'if [[ "${EXPERIMENT_MODE}" == "st-pilot" ]]; then' in text
    assert 'SCORING_ARM}" != "rubric-rlcr-st"' in text
    assert 'TOTAL_STEPS=${TOTAL_STEPS:-1}' in text
    assert 'SAVE_FREQ=${SAVE_FREQ:-1}' in text
    assert 'export CYGNUS_ST_GRADIENT_PILOT=1' in text
    assert 'export CYGNUS_ST_GRADIENT_PILOT=0' in text
    assert 'env_vars.CYGNUS_ST_GRADIENT_PILOT=' in text
    assert 'ST_GRADIENT_PILOT=${ST_GRADIENT_PILOT}' in text
    assert 'ST_PILOT=1' in text
    assert 'EXPERIMENT_MODE=st-pilot' in text


def test_full_mode_rejects_an_ambient_gradient_pilot_before_path_checks(tmp_path):
    result = ScoringArmLauncherFixture().run_sync(
        tmp_path,
        SCORING_ARM="rubric-rlcr-st",
        CYGNUS_ST_GRADIENT_PILOT="1",
    )

    assert result.returncode == 2
    assert "CYGNUS_ST_GRADIENT_PILOT" in result.stderr
    assert not list(tmp_path.iterdir())


def test_pilot_mode_is_only_for_the_st_arm_before_path_checks(tmp_path):
    result = ScoringArmLauncherFixture().run_sync(
        tmp_path,
        EXPERIMENT_MODE="st-pilot",
    )

    assert result.returncode == 2
    assert "st-pilot" in result.stderr
    assert not list(tmp_path.iterdir())


def test_pilot_mode_rejects_a_second_training_step_before_path_checks(tmp_path):
    result = ScoringArmLauncherFixture().run_sync(
        tmp_path,
        SCORING_ARM="rubric-rlcr-st",
        EXPERIMENT_MODE="st-pilot",
        TOTAL_STEPS="2",
    )

    assert result.returncode == 2
    assert "one shared actor update" in result.stderr
    assert not list(tmp_path.iterdir())


def test_pilot_precheck_platform_command_supports_python310():
    text = SYNC_LAUNCHER.read_text(encoding="utf-8")
    prefix = "    /usr/bin/python3 -c '"
    command = next(
        line
        for line in text.splitlines()
        if line.startswith(prefix) and "PRECHECK PLATFORM" in line
    )

    assert command.endswith("'")
    source = command[len(prefix) : -1]
    ast.parse(source, feature_version=(3, 10))


def test_real_training_requires_a_clean_fixed_source_revision():
    text = SYNC_LAUNCHER.read_text(encoding="utf-8")

    assert '"${CYGNUS_SOURCE_REVISION}" != "${SOURCE_REVISION}"' in text
    assert "real training requires a clean Git deployment" in text
    assert "rev-parse HEAD" in text


def test_frozen_launcher_substitution_preserves_later_mode_defaults():
    text = SYNC_LAUNCHER.read_text(encoding="utf-8")
    source = text.replace('EXPERIMENT_MODE=${EXPERIMENT_MODE:-full}', 'EXPERIMENT_MODE="st-pilot"', 1)

    assert 'EXPERIMENT_MODE=${EXPERIMENT_MODE:-full}' in source
    assert 'TOTAL_STEPS=${TOTAL_STEPS:-1}' in source
    assert source.count('EXPERIMENT_MODE=${EXPERIMENT_MODE:-full}') == 1

"""The launcher's arm wiring: validation, resume guard, and record location.

These tests drive the shell entry point the way an operator does. The arm
validation runs before any path, mount, or cluster check, so a rejected
invocation exits 2 without touching the persistent volume. The text assertions
pin the parts that only run on a real cluster.
"""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh"
BASELINES = (
    ROOT / "scripts" / "launch_grpo_cygnus.sh",
    ROOT / "scripts" / "launch_rlcr_cygnus.sh",
    ROOT / "scripts" / "launch_rubric_rlcr_async_cygnus.sh",
)


class LauncherRun:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path

    def env(self, **overrides: str) -> dict[str, str]:
        values = {
            "MODEL_PATH": str(self.tmp_path / "model"),
            "DATA_DIR": str(self.tmp_path / "data"),
            "HEALTH_SLICE_PATH": str(self.tmp_path / "health.jsonl"),
            "CKPT_ROOT": str(self.tmp_path / "checkpoints"),
        }
        values.update(overrides)
        return {**os.environ, **values, "RUBRIC_LOG_TEE": "0"}

    def __call__(self, **overrides: str):
        return subprocess.run(
            ["bash", str(LAUNCHER)],
            env=self.env(**overrides),
            capture_output=True,
            text=True,
            check=False,
        )


@pytest.fixture
def launcher(tmp_path):
    return LauncherRun(tmp_path)


def test_an_unknown_arm_is_rejected_before_any_path_check(launcher):
    result = launcher(REWARD_ARM="c")

    assert result.returncode == 2
    assert "REWARD_ARM must be a or b" in result.stderr


@pytest.mark.parametrize("arm", ["", "a"])
def test_a_tau_without_the_bimodal_arm_is_rejected(launcher, arm):
    result = launcher(REWARD_ARM=arm, REWARD_TAU="0.3")

    assert result.returncode == 2
    assert "REWARD_TAU" in result.stderr


def test_an_arm_needs_the_shared_record_directory(launcher):
    result = launcher(REWARD_ARM="b", REWARD_TAU="0.2")

    assert result.returncode == 2
    assert "ARM_RECORD_DIR" in result.stderr


def test_the_record_directory_without_an_arm_is_rejected(launcher):
    result = launcher(ARM_RECORD_DIR="/mnt/checkpoints/arm-records")

    assert result.returncode == 2
    assert "ARM_RECORD_DIR" in result.stderr


def test_a_resume_must_keep_the_frozen_arm():
    text = LAUNCHER.read_text(encoding="utf-8")

    assert (
        'for FROZEN_KEY in REWARD_ARM REWARD_SHAPE REWARD_TAU ARM_RECORD_DIR; do'
        in text
    )
    assert 'if [[ "${FROZEN_VALUE}" != "${!FROZEN_KEY}" ]]; then' in text
    assert "was frozen with" in text
    assert 'use a new RUN_NAME for another arm or tau' in text


def test_the_frozen_launch_script_pins_the_arm():
    text = LAUNCHER.read_text(encoding="utf-8")

    assert (
        r'sed -i "s|^REWARD_ARM=.*|REWARD_ARM=\"${REWARD_ARM}\"|"' in text
    )
    assert (
        r'sed -i "s|^ARM_RECORD_DIR=.*|ARM_RECORD_DIR=\"${ARM_RECORD_DIR}\"|"'
        in text
    )


def test_an_arm_run_rerenders_and_refuses_a_stale_override_cache():
    text = LAUNCHER.read_text(encoding="utf-8")

    assert 'if [[ ! -f "${RECIPE_OVERRIDES}" || -n "${REWARD_ARM}" ]]; then' in text
    assert 'cmp -s "${RECIPE_RENDER}" "${RECIPE_OVERRIDES}"' in text
    assert "does not match this arm's render" in text


def test_the_arm_record_goes_to_the_shared_directory():
    text = LAUNCHER.read_text(encoding="utf-8")

    assert '--record-dir "${ARM_RECORD_DIR}"' in text
    assert '--run-dir "${RUN_DIR}"' not in text
    assert 'ARM_RECORD_ARGS+=(--reward-shape "${REWARD_SHAPE}")' in text
    assert 'ARM_RECORD_ARGS+=(--reward-tau "${REWARD_TAU}")' in text


def test_the_old_arm_pins_the_health_manager_class():
    text = LAUNCHER.read_text(encoding="utf-8")

    assert (
        "AGENT_LOOP_MANAGER_CLASS=${AGENT_LOOP_MANAGER_CLASS:-"
        "cygnus.adapters.health.HealthAgentLoopManager}" in text
    )
    assert (
        '"${AGENT_LOOP_MANAGER_CLASS}" != '
        '"cygnus.adapters.health.HealthAgentLoopManager"' in text
    )


def test_the_resume_guard_freezes_the_manager_class_and_mini_batch():
    text = LAUNCHER.read_text(encoding="utf-8")

    assert 'FROZEN_MANAGER_CLASS=$(sed -n "s/^AGENT_LOOP_MANAGER_CLASS=//p"' in text
    assert 'FROZEN_MINI_BATCH=$(sed -n "s/^PPO_MINI_BATCH_SIZE=//p"' in text
    assert "was frozen with AGENT_LOOP_MANAGER_CLASS=" in text
    assert "was frozen with PPO_MINI_BATCH_SIZE=" in text


def test_the_frozen_launch_script_pins_the_manager_class():
    text = LAUNCHER.read_text(encoding="utf-8")

    assert (
        r'sed -i "s|^AGENT_LOOP_MANAGER_CLASS=.*|'
        r'AGENT_LOOP_MANAGER_CLASS=\"${AGENT_LOOP_MANAGER_CLASS}\"|"'
        in text
    )


def test_the_default_run_pins_the_paper_shape():
    text = LAUNCHER.read_text(encoding="utf-8")

    assert "export CYGNUS_REWARD_SHAPE=paper" in text
    assert "unset CYGNUS_REWARD_TAU" in text


@pytest.mark.parametrize("launcher_path", BASELINES)
def test_every_baseline_pins_the_paper_shape(launcher_path):
    text = launcher_path.read_text(encoding="utf-8")

    assert "export CYGNUS_REWARD_SHAPE=paper" in text
    assert "unset CYGNUS_REWARD_TAU" in text

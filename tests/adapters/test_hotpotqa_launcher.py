"""The independent HotPotQA shell launcher contract and safety wiring."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from cygnus.adapters.hotpotqa_resume import HotpotQaFrozenArtifactManifest
from cygnus.cli.launch_hotpotqa_async_cygnus import HotpotQaShellContract
from tests.adapters.test_hotpotqa_report import PersistentTestRoot, ReportRunFixture

TRACED_SHELL_CONTRACT = "cygnus/cli/launch_hotpotqa_async_cygnus.py"

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts" / "launch_hotpotqa_async_cygnus.sh"
MATH_LAUNCHERS = (
    ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh",
    ROOT / "scripts" / "launch_rubric_rlcr_async_cygnus.sh",
)


class LauncherInvocation:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.persistent_root = PersistentTestRoot("launcher-inputs")
        self.model = self.persistent_root.path / "model"
        self.data = self.persistent_root.path / "data"
        self.persistent = self.persistent_root.path / "persistent"
        self.packages = tmp_path / "python-packages"
        self.verl_das = tmp_path / "verl-das"
        for directory in (self.model, self.data, self.persistent, self.packages):
            directory.mkdir(parents=True, exist_ok=True)
        (self.data / "train.parquet").write_bytes(b"train")
        (self.data / "test.parquet").write_bytes(b"test")
        (self.verl_das / "third_party" / "verl" / "verl").mkdir(parents=True)

    def run(self, **overrides: str) -> subprocess.CompletedProcess:
        env = {
            **os.environ,
            "MODEL_PATH": str(self.model),
            "DATA_DIR": str(self.data),
            "PERSISTENT_ROOT": str(self.persistent),
            "CYGNUS_PYTHON_PACKAGES": str(self.packages),
            "VERL_DAS_ROOT": str(self.verl_das),
            "PRECHECK_ONLY": "1",
            "HOTPOTQA_LOG_TEE": "0",
            "HOTPOTQA_SMOKE_GATE_PYTHON": os.environ.get("HOTPOTQA_TEST_PYTHON", sys.executable),
        }
        env.update(overrides)
        return subprocess.run(
            ["bash", str(LAUNCHER)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            cwd=ROOT,
        )


def test_launcher_is_valid_bash_and_is_a_separate_entry_point():
    syntax = subprocess.run(
        ["bash", "-n", str(LAUNCHER)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr
    assert LAUNCHER.is_file()
    assert all(path.is_file() for path in MATH_LAUNCHERS)


@pytest.mark.parametrize(
    "key,value",
    [
        ("EXPERIMENT_MODE", "debug"),
        ("TOTAL_STEPS", "311"),
        ("TOTAL_STEPS", "4"),
        ("TRAIN_BATCH", "32"),
        ("ROLLOUT_N", "16"),
        ("MINI_BATCH", "32"),
        ("MICRO_BATCH", "2"),
        ("MAX_PROMPT_LEN", "2048"),
        ("MAX_RESPONSE_LEN", "1024"),
        ("MAX_MODEL_LEN", "7167"),
        ("SAVE_FREQ", "10"),
        ("RESUME_MODE", "disable"),
        ("HEALTH_ENABLED", "1"),
        ("CONFIDENCE_SOURCE", "scoring_segment"),
        ("REWARD_DOMAIN", "math"),
        ("REWARD_SHAPE", "bimodal"),
        ("REWARD_TAU", "0.2"),
        ("DEFERRED_SCORING", "0"),
        ("SCORING_MAX_TOKENS", "256"),
        ("SCORING_REASK_MAX_TOKENS", "10"),
        ("SCORING_CONCURRENCY", "1"),
        ("REWARD_NUM_WORKERS", "1"),
        ("GPU_MEM_UTIL", "0.30"),
        ("TENSOR_PARALLEL", "2"),
        ("OPTIMIZER_OFFLOAD", "true"),
        ("FSDP_OFFLOAD_POLICY", "false"),
        ("PYTHON_EXECUTABLE", "/usr/local/bin/python3"),
        ("RUN_SHA", "badc0de"),
        ("RUN_NAME", "hotpotqa-smoke-20261216-abcdef1"),
    ],
)
def test_full_launcher_rejects_every_downgrade_before_any_run_site_or_ray(
    tmp_path, key, value
):
    invocation = LauncherInvocation(tmp_path)

    result = invocation.run(PRECHECK_ONLY="1", **{key: value})

    assert result.returncode == 2
    assert not (invocation.persistent / "cygnus" / "hotpotqa-full-20261216-abcdef1").exists()
    assert list(invocation.persistent.iterdir()) == []
    assert "ray stop" not in result.stdout


@pytest.mark.parametrize(
    "key,value",
    [
        ("TOTAL_STEPS", "8"),
        ("TOTAL_STEPS", "312"),
        ("TRAIN_BATCH", "64"),
        ("ROLLOUT_N", "16"),
        ("MINI_BATCH", "64"),
        ("SAVE_FREQ", "60"),
        ("RESUME_MODE", "auto"),
        ("REWARD_DOMAIN", "math"),
        ("CONFIDENCE_SOURCE", "scoring_segment"),
        ("DEFERRED_SCORING", "0"),
        ("REWARD_SHAPE", "bimodal"),
        ("HEALTH_ENABLED", "1"),
        ("MAX_RESPONSE_LEN", "768"),
        ("RUN_NAME", "hotpotqa-full-20261216-abcdef1"),
    ],
)
def test_smoke_launcher_allows_only_scale_changes_and_no_auto_resume(
    tmp_path, key, value
):
    invocation = LauncherInvocation(tmp_path)

    result = invocation.run(EXPERIMENT_MODE="smoke", **{key: value})

    assert result.returncode == 2
    assert "HotPotQA" in result.stderr
    assert not (invocation.persistent / "cygnus").exists()
    assert list(invocation.persistent.iterdir()) == []


def test_launcher_precheck_runs_before_any_directory_or_ray_creation():
    text = LAUNCHER.read_text(encoding="utf-8")
    code = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )

    assert 'if [[ "${PRECHECK_ONLY}" == "1" ]]' in code
    assert code.index("precheck_hotpotqa.py") < code.index(
        'if [[ "${PRECHECK_ONLY}" == "1" ]]'
    )
    assert code.index('if [[ "${PRECHECK_ONLY}" == "1" ]]') < code.index(
        "prepare_hotpotqa_run.py"
    )
    assert code.index("prepare_hotpotqa_run.py") < code.index("main_ppo")
    assert "mkdir" not in code.split("precheck_hotpotqa.py")[0]
    assert "ray stop" not in code
    assert "ray stop --force" not in code


def test_launcher_helper_python_calls_use_the_frozen_pythonpath():
    text = LAUNCHER.read_text(encoding="utf-8")
    code = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )

    assert (
        'export PYTHONPATH="${CYGNUS_PYTHON_PACKAGES}:${REPO_ROOT}:'
        "${VERL_DAS_ROOT}:${VERL_DAS_ROOT}/third_party/verl"
        '${PYTHONPATH:+:${PYTHONPATH}}"'
    ) in code
    assert 'PYTHONPATH="${REPO_ROOT}" "${PYTHON_EXECUTABLE}"' not in code
    assert code.index("export PYTHONPATH=") < code.index("render_verl_recipe.py")
    assert code.index("export PYTHONPATH=") < code.index("precheck_hotpotqa.py")


def test_launcher_uses_the_persistent_input2_equivalent_layout():
    text = LAUNCHER.read_text(encoding="utf-8")

    assert "PERSISTENT_ROOT=${PERSISTENT_ROOT:-/input2}" in text
    assert 'CYGNUS_ROOT="${PERSISTENT_ROOT}/cygnus"' in text
    assert 'RUN_DIR="${CYGNUS_ROOT}/${RUN_NAME}/runs"' in text
    assert 'CKPT_DIR="${CYGNUS_ROOT}/${RUN_NAME}/checkpoints"' in text
    assert 'DIAG_DIR="${RUN_DIR}/reward_diagnostics"' in text
    assert 'PLACEHOLDER_DIAG_DIR="${RUN_DIR}/reward_diagnostics_rollout"' in text
    assert 'EVIDENCE_DIR="${RUN_DIR}/deferred_scoring"' in text


def test_launcher_pins_the_q_async_wiring_and_no_global_hip_or_sleep_override():
    text = LAUNCHER.read_text(encoding="utf-8")
    code = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )

    assert 'export CYGNUS_REWARD_DOMAIN="${REWARD_DOMAIN}"' in code
    assert "REWARD_DOMAIN=${REWARD_DOMAIN:-qa}" in code
    assert "export CYGNUS_REWARD_SHAPE=paper" in code
    assert "unset CYGNUS_REWARD_TAU" in code
    assert 'export CYGNUS_CONFIDENCE_SOURCE="${CONFIDENCE_SOURCE}"' in code
    assert "CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-none}" in code
    assert 'export CYGNUS_DEFERRED_SCORING="${DEFERRED_SCORING}"' in code
    assert 'export CYGNUS_DEFERRED_SCORING_DIR="${EVIDENCE_DIR}"' in code
    assert 'export CYGNUS_DEFERRED_DIAGNOSTICS_DIR="${DIAG_DIR}"' in code
    assert 'export CYGNUS_REWARD_DIAGNOSTICS_DIR="${PLACEHOLDER_DIAG_DIR}"' in code
    assert 'export CYGNUS_SCORING_MAX_TOKENS="${SCORING_MAX_TOKENS}"' in code
    assert (
        'export CYGNUS_SCORING_REASK_MAX_TOKENS="${SCORING_REASK_MAX_TOKENS}"' in code
    )
    assert 'export CYGNUS_SCORING_CONCURRENCY="${SCORING_CONCURRENCY}"' in code
    assert 'export CYGNUS_HEALTH_ENABLED="${HEALTH_ENABLED}"' in code
    assert 'export VLLM_PLUGINS=""' in code
    assert "HIP_VISIBLE_DEVICES" not in code
    assert "+actor_rollout_ref.rollout.enable_sleep_mode=false" in code
    assert "PYTHON_EXECUTABLE=${PYTHON_EXECUTABLE:-/usr/bin/python3}" in code
    assert "/usr/bin/python3" in code
    assert "--require-full-hotpotqa" in code
    assert "trainer.max_actor_ckpt_to_keep=1000" in code
    assert "trainer.del_local_ckpt_after_load=False" in code
    assert "CygnusDeferredScoringReplayBuffer" in code
    assert "deferred_sampling.py" in code
    assert "verl_reward.py" in code
    assert "scripts/source_revision.sh" in code


def test_launcher_checks_checkpoint_completeness_and_writes_summaries():
    text = LAUNCHER.read_text(encoding="utf-8")

    assert "global_step_${TOTAL_STEPS}" in text
    assert "finalize_hotpotqa_run.py" in text
    assert "trap finish_run EXIT" in text
    assert 'echo "${status}" > "${RUN_DIR}/exit_code"' in text
    assert 'rm -f "${RUN_DIR}/exit_code"' in text
    assert "launch_record.json" in text
    assert "recipe_overrides.txt" in text
    assert "launch_env.txt" in text
    assert "launch.sh" in text
    assert "frozen_artifacts.json" in text
    assert "launch_history.jsonl" in text


def test_launcher_never_mutates_the_existing_math_launchers_defaults():
    math = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )
    math_async = (ROOT / "scripts" / "launch_rubric_rlcr_async_cygnus.sh").read_text(
        encoding="utf-8"
    )
    assert "TOTAL_STEPS=${TOTAL_STEPS:-234}" in math
    assert "TOTAL_STEPS=${TOTAL_STEPS:-12}" in math_async
    assert "REWARD_DOMAIN" not in math
    assert "REWARD_DOMAIN" not in math_async


class LauncherSourceContract:
    """Reads executable launcher lines without comments."""

    def noncomment_code(self) -> str:
        text = LAUNCHER.read_text(encoding="utf-8")
        return "\n".join(
            line for line in text.splitlines() if not line.lstrip().startswith("#")
        )


def test_finish_run_finalizes_without_swallowing_summary_or_report_failures():
    code = LauncherSourceContract().noncomment_code()

    assert "finalize_hotpotqa_run.py" in code
    assert '--training-exit-code "${status}"' in code
    assert "postprocess_status.json" in code
    finish = code.split("finish_run()", 1)[1]
    assert "summarize_reward_diagnostics.py" not in finish
    assert "summarize_scoring_costs.py" not in finish
    assert "summarize_deferred_scoring.py" not in finish
    assert "report_hotpotqa_run.py" not in finish
    for line in finish.splitlines():
        assert not line.rstrip().endswith("|| true")
    assert "if (( status == 0 ))" in finish
    assert 'echo "1" > "${RUN_DIR}/exit_code"' in finish
    assert 'exit "${status}"' in finish


def test_launcher_samples_device_utilization_to_the_persistent_run_dir():
    code = LauncherSourceContract().noncomment_code()

    assert 'HY_SMI_LOG="${RUN_DIR}/hy_smi.log"' in code
    assert "HY_SMI_INTERVAL=${HY_SMI_INTERVAL:-10}" in code
    assert "sample_hotpotqa_devices.py" in code
    assert '--log "${HY_SMI_LOG}"' in code
    assert '--interval "${HY_SMI_INTERVAL}"' in code
    assert code.index("sample_hotpotqa_devices.py") < code.index("main_ppo")
    assert code.index("prepare_hotpotqa_run.py") < code.index(
        "sample_hotpotqa_devices.py"
    )
    assert "HY_SMI_SAMPLER_PID" in code
    assert 'kill -TERM "${HY_SMI_SAMPLER_PID}"' in code
    assert "pkill" not in code
    assert "killall" not in code
    assert 'wait "${HY_SMI_SAMPLER_PID}"' in code
    finish = code.split("finish_run()", 1)[1]
    assert "stop_device_sampler" in finish
    assert "hy_smi.log" in code
    assert "hy-smi" in code


def test_launcher_device_sampler_does_not_block_or_fail_training():
    code = LauncherSourceContract().noncomment_code()
    start_lines = []
    for line in code.split("start_device_sampler()", 1)[1].splitlines():
        if line == "}":
            break
        start_lines.append(line)
    start = "\n".join(start_lines)

    assert "&" in start
    assert "exit" not in start
    assert "set -e" not in start


def test_full_launch_requires_independent_smoke_before_any_run_or_ray(tmp_path):
    invocation = LauncherInvocation(tmp_path)
    invocation.persistent.mkdir(parents=True, exist_ok=True)
    precheck = tmp_path / "precheck-stamp"
    python = tmp_path / "python"
    python.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        f"pathlib.Path({str(precheck)!r}).touch()\n"
        "print(sys.argv)\n",
        encoding="utf-8",
    )
    python.chmod(0o755)

    result = invocation.run(
        PYTHON_EXECUTABLE=str(python),
        PRECHECK_ONLY="1",
    )

    assert result.returncode == 2
    assert "smoke" in result.stderr.lower()
    assert not precheck.exists()
    assert not (invocation.persistent / "cygnus").exists()


def test_full_launcher_uses_shared_contract_values_and_smoke_gate(tmp_path):
    assert HotpotQaShellContract().defaults("full")["TOTAL_STEPS"] == "312"
    assert HotpotQaShellContract().defaults("smoke")["TOTAL_STEPS"] == "4"
    assert HotpotQaShellContract().defaults("full")["MAX_MODEL_LEN"] == "7168"


def test_valid_smoke_allows_full_to_reach_read_only_host_precheck(tmp_path):
    smoke = ReportRunFixture(tmp_path / "smoke", mode="smoke")
    smoke.complete(include_evaluation=False)
    source = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    record = smoke.layout.launch_record
    launch = json.loads(record.read_text(encoding="utf-8"))
    launch["source_revision"] = {"run_sha": source, "description": source}
    record.write_text(json.dumps(launch), encoding="utf-8")
    lines = []
    for line in smoke.layout.launch_env.read_text(encoding="utf-8").splitlines():
        key = line.split("=", 1)[0]
        if key in {"RUN_SHA", "CYGNUS_SOURCE_REVISION"}:
            line = f"{key}={source}"
        lines.append(line)
    smoke.layout.launch_env.write_text("\n".join(lines) + "\n", encoding="utf-8")
    smoke.layout.frozen_manifest.unlink()
    HotpotQaFrozenArtifactManifest().write(smoke.run_dir)
    invocation = LauncherInvocation(tmp_path / "smoke" / "full")
    unused_persistent = invocation.persistent
    invocation.persistent = smoke.persistent
    shutil.rmtree(unused_persistent, ignore_errors=True)
    marker = tmp_path / "host-precheck-reached"
    dtk = tmp_path / "dtk-env.sh"
    dtk.write_text(f"touch {marker}\n", encoding="utf-8")

    result = invocation.run(
        PRECHECK_ONLY="1",
        DTK_ENV_PATH=str(dtk),
    )

    assert "SMOKE_GATE PASS" in result.stdout, result.stdout + result.stderr
    assert marker.exists(), result.stdout + result.stderr
    assert sorted(path.name for path in (invocation.persistent / "cygnus").iterdir()) == [smoke.run_name]

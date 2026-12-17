"""Contract tests at the launcher/precheck seam for the paper and bimodal arms.

These tests drive the real production launchers and the real precheck/render
commands through their plan mode (``PLAN_ONLY=1``) in a temporary filesystem.
Plan mode runs the same production functions as a cluster launch -- arm
validation, recipe rendering, shared arm-record writing, and reward-shape
export -- and exits before the DCU-only checks (mounts, ``/opt/dtk``, GPUs).

Evidence limits:

* The rendered recipe file, the arm deployment JSON, and the emitted plan are
  observable execution artifacts of the real launcher commands.
* The reward adapter probe runs the real ``VerlRewardManager`` and the real
  diagnostics field names with recorded DataProto/tokenizer doubles. It is
  adapter-contract evidence, not a completed DCU training run.
* Source-text assertions remain only where a launcher cannot be executed
  locally (the remote cluster boundary); those assertions are labelled with
  their evidence limits.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from cygnus.adapters.verl_config import GrpoRecipe

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh"
BASELINES = (
    ROOT / "scripts" / "launch_grpo_cygnus.sh",
    ROOT / "scripts" / "launch_rlcr_cygnus.sh",
    ROOT / "scripts" / "launch_rubric_rlcr_async_cygnus.sh",
)
RECIPE_PATH = ROOT / "configs" / "verl" / "rubric-rlcr.yaml"
SHAPE_OVERRIDE = (
    "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_SHAPE"
)
TAU_OVERRIDE = "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_TAU"

# The reward adapter probe is run as a separate process with the environment
# the launcher plan exported. It uses the real VerlRewardManager (the class
# verl loads through importlib) and the real diagnostics JSONL field names.
# The DataProto/tokenizer doubles mirror the container shape verl hands the
# manager; this is adapter-contract evidence, not a DCU run.
ADAPTER_PROBE = r"""
import asyncio
import json
import os
from pathlib import Path

from cygnus.adapters.verl_reward import (
    RewardDiagnosticsLog,
    VerlRewardManager,
)
from tests.adapters.fakes import FakeDataProto, FakeTensor, TokenTableTokenizer

PROMPT = "\n\nPROBLEM: What is 1 + 1?\n\n"
SOLVE = "1 + 1 = 2</think><answer>2</answer>"
tokenizer = TokenTableTokenizer({1: PROMPT, 2: SOLVE})
data = FakeDataProto(
    batch={
        "prompts": FakeTensor([[1]]),
        "responses": FakeTensor([[2]]),
        "attention_mask": FakeTensor([[1, 1]]),
    },
    non_tensor_batch={
        "uid": ["group-1"],
        "reward_model": [{"style": "rule", "ground_truth": "2"}],
        "extra_info": [{"question": "What is 1 + 1?"}],
        "raw_prompt": [[
            {"role": "user", "content": "\n\nPROBLEM: What is 1 + 1?\n\n"},
        ]],
        "tool_extra_fields": [{
            "scoring_text": "<confidence>0.8</confidence>",
            "scoring_parse_status": "success",
        }],
    },
)
diagnostics_dir = Path(os.environ["CYGNUS_REWARD_DIAGNOSTICS_DIR"])
manager = VerlRewardManager(
    config={
        "reward": {"num_workers": 1},
        "actor_rollout_ref": {"rollout": {"n": 1}},
    },
    tokenizer=tokenizer,
    diagnostics=RewardDiagnosticsLog.from_directory(str(diagnostics_dir)),
    confidence_source="scoring_segment",
    group_size=1,
)
result = asyncio.run(manager.run_single(data))
files = sorted(diagnostics_dir.glob("reward-diagnostics-*.jsonl"))
row = json.loads(files[-1].read_text(encoding="utf-8").splitlines()[-1])
print(json.dumps({
    "reward": result["reward_score"],
    "reward_shape": row["reward_shape"],
    "reward_tau": row["reward_tau"],
    "gate": row["gate"],
    "shape_term": row["shape_term"],
    "parse_status": row["parse_status"],
}))
"""


@dataclass
class PlanObservation:
    """What a plan-mode launcher run left behind for the contract to inspect."""

    returncode: int
    stdout: str
    stderr: str
    plan: dict[str, str]
    recipe_lines: list[str]
    record: dict | None
    run_dir: Path
    record_dir: Path


class PlanRunner:
    """Runs a launcher in plan mode against a temporary filesystem."""

    def __init__(self, launcher: Path) -> None:
        self.launcher = launcher

    def environment(
        self,
        tmp_path: Path,
        *,
        arm: str = "",
        tau: str = "",
        record_dir: Path | None = None,
        ambient: dict[str, str] | None = None,
        run_name: str = "plan-contract",
    ) -> dict[str, str]:
        env = {
            key: value
            for key, value in os.environ.items()
            if key
            not in {
                "REWARD_ARM",
                "REWARD_TAU",
                "ARM_RECORD_DIR",
                "CYGNUS_REWARD_SHAPE",
                "CYGNUS_REWARD_TAU",
                "PLAN_ONLY",
                "PRECHECK_ONLY",
            }
        }
        env.update(
            {
                "PLAN_ONLY": "1",
                "RUN_NAME": run_name,
                "MODEL_PATH": str(tmp_path / "model"),
                "DATA_DIR": str(tmp_path / "data"),
                "HEALTH_SLICE_PATH": str(tmp_path / "health.jsonl"),
                "CKPT_ROOT": str(tmp_path / "ckpt"),
                "PYTHON_BIN": sys.executable,
                "RUBRIC_LOG_TEE": "0",
                "GRPO_LOG_TEE": "0",
                "RLCR_LOG_TEE": "0",
            }
        )
        if arm:
            env["REWARD_ARM"] = arm
        if tau:
            env["REWARD_TAU"] = tau
        if record_dir is not None:
            env["ARM_RECORD_DIR"] = str(record_dir)
        if ambient:
            env.update(ambient)
        return env

    def observe(
        self,
        tmp_path: Path,
        *,
        arm: str = "",
        tau: str = "",
        record_dir: Path | None = None,
        ambient: dict[str, str] | None = None,
        run_name: str = "plan-contract",
    ) -> PlanObservation:
        env = self.environment(
            tmp_path,
            arm=arm,
            tau=tau,
            record_dir=record_dir,
            ambient=ambient,
            run_name=run_name,
        )
        result = subprocess.run(
            ["bash", str(self.launcher)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        run_dir = tmp_path / "ckpt" / "cygnus" / run_name / "runs"
        plan_path = run_dir / "plan.txt"
        plan: dict[str, str] = {}
        if plan_path.is_file():
            for line in plan_path.read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition("=")
                plan[key] = value
        recipe_lines: list[str] = []
        if plan.get("recipe_overrides"):
            recipe_file = Path(plan["recipe_overrides"])
            if recipe_file.is_file():
                recipe_lines = recipe_file.read_text(encoding="utf-8").splitlines()
        record = None
        if plan.get("arm_record"):
            record_file = Path(plan["arm_record"])
            if record_file.is_file():
                record = json.loads(record_file.read_text(encoding="utf-8"))
        return PlanObservation(
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            plan=plan,
            recipe_lines=recipe_lines,
            record=record,
            run_dir=run_dir,
            record_dir=Path(plan.get("record_dir") or (tmp_path / "ckpt" / "arm-records")),
        )


class PlanContract:
    """The observable contract of one plan-mode launcher run."""

    @staticmethod
    def expected_recipe_lines(shape: str, tau: str | None) -> list[str]:
        lines = GrpoRecipe.load(RECIPE_PATH).overrides()
        lines.append(f"{SHAPE_OVERRIDE}={shape}")
        if shape == "bimodal":
            lines.append(f'{TAU_OVERRIDE}="{tau}"')
        return lines

    @staticmethod
    def assert_arm_plan(
        observation: PlanObservation,
        *,
        arm: str,
        shape: str,
        tau: str | None,
    ) -> None:
        assert observation.returncode == 0, observation.stderr
        assert observation.plan["reward_arm"] == arm
        assert observation.plan["reward_shape"] == shape
        assert observation.plan["reward_tau"] == ("" if tau is None else tau)
        assert observation.recipe_lines == PlanContract.expected_recipe_lines(
            shape, tau
        )
        record_dir = observation.record_dir
        assert observation.plan["record_dir"] == str(record_dir)
        assert observation.plan["arm_record"] == str(
            record_dir / f"arm_deployment-{arm}.json"
        )
        assert observation.record is not None
        assert observation.record["arm"] == arm
        assert observation.record["reward_shape"] == shape
        assert observation.record["reward_tau"] == (
            None if tau is None else float(tau)
        )
        # The shared record lives in ARM_RECORD_DIR, never in the arm's run dir.
        assert not (observation.run_dir / f"arm_deployment-{arm}.json").exists()

    @staticmethod
    def assert_paper_plan(plan: dict[str, str]) -> None:
        assert plan["reward_shape"] == "paper"
        assert plan["reward_tau"] == ""


def test_the_paper_arm_plan_renders_its_recipe_and_shared_record(tmp_path):
    record_dir = tmp_path / "ckpt" / "arm-records"

    observation = PlanRunner(LAUNCHER).observe(
        tmp_path, arm="a", record_dir=record_dir
    )

    PlanContract.assert_arm_plan(observation, arm="a", shape="paper", tau=None)


def test_the_bimodal_arm_plan_renders_its_recipe_and_shared_record(tmp_path):
    record_dir = tmp_path / "ckpt" / "arm-records"

    observation = PlanRunner(LAUNCHER).observe(
        tmp_path, arm="b", tau="0.3", record_dir=record_dir
    )

    PlanContract.assert_arm_plan(observation, arm="b", shape="bimodal", tau="0.3")


class AdapterProbe:
    """Runs the real reward manager under the environment the plan exported.

    This is adapter-contract evidence: the real ``VerlRewardManager`` reads the
    exported shape/tau and writes its diagnostics with the real field names.
    The DataProto/tokenizer doubles are recorded container shapes, not a DCU
    run.
    """

    @staticmethod
    def run(tmp_path: Path, plan: dict[str, str]) -> dict:
        env = {
            key: value
            for key, value in os.environ.items()
            if key
            not in {
                "CYGNUS_REWARD_SHAPE",
                "CYGNUS_REWARD_TAU",
                "CYGNUS_CONFIDENCE_SOURCE",
                "CYGNUS_REWARD_DIAGNOSTICS_DIR",
                "CYGNUS_ROLLOUT_N",
                "CYGNUS_GROUP_TIMEOUT_S",
            }
        }
        diagnostics = tmp_path / "adapter-diagnostics"
        env.update(
            {
                "PYTHONPATH": str(ROOT),
                "CYGNUS_CONFIDENCE_SOURCE": "scoring_segment",
                "CYGNUS_REWARD_SHAPE": plan["reward_shape"],
                "CYGNUS_REWARD_DIAGNOSTICS_DIR": str(diagnostics),
                "CYGNUS_ROLLOUT_N": "1",
                "CYGNUS_GROUP_TIMEOUT_S": "5",
            }
        )
        if plan["reward_tau"]:
            env["CYGNUS_REWARD_TAU"] = plan["reward_tau"]
        result = subprocess.run(
            [sys.executable, "-c", ADAPTER_PROBE],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    @staticmethod
    def expected_gate(
        confidence: float, tau: float, midpoint: float = 0.5
    ) -> float:
        """The spec's logistic gate, computed independently of the kernel."""
        def logistic(value: float) -> float:
            return 1.0 / (1.0 + math.exp(-value))

        lower = logistic(-midpoint / tau)
        upper = logistic((1.0 - midpoint) / tau)
        return (logistic((confidence - midpoint) / tau) - lower) / (
            upper - lower
        )


def test_the_paper_arm_plan_export_selects_the_paper_reward_shape(tmp_path):
    record_dir = tmp_path / "ckpt" / "arm-records"
    observation = PlanRunner(LAUNCHER).observe(
        tmp_path, arm="a", record_dir=record_dir
    )

    result = AdapterProbe.run(tmp_path, observation.plan)

    assert result["reward_shape"] == "paper"
    assert result["reward_tau"] is None
    assert result["gate"] is None
    assert result["shape_term"] is None
    # Paper reward at outcome=1, confidence=0.8:
    # 0.5 + 0.5 * outcome + 0.5 * (1 - (outcome - confidence) ** 2).
    assert result["reward"] == pytest.approx(1.48)


def test_the_bimodal_arm_plan_export_selects_the_bimodal_shape_and_tau(tmp_path):
    record_dir = tmp_path / "ckpt" / "arm-records"
    observation = PlanRunner(LAUNCHER).observe(
        tmp_path, arm="b", tau="0.3", record_dir=record_dir
    )

    result = AdapterProbe.run(tmp_path, observation.plan)

    gate = AdapterProbe.expected_gate(0.8, 0.3)
    assert result["reward_shape"] == "bimodal"
    assert result["reward_tau"] == 0.3
    assert result["gate"] == pytest.approx(gate)
    assert result["reward"] == pytest.approx(0.7 + 0.8 * gate)
    assert result["shape_term"] == pytest.approx(0.7 + 0.8 * gate - 1.48)


def test_the_bimodal_arm_plan_defaults_its_tau_to_two_tenths(tmp_path):
    record_dir = tmp_path / "ckpt" / "arm-records"
    observation = PlanRunner(LAUNCHER).observe(
        tmp_path, arm="b", record_dir=record_dir
    )

    assert observation.plan["reward_tau"] == "0.2"
    result = AdapterProbe.run(tmp_path, observation.plan)

    gate = AdapterProbe.expected_gate(0.8, 0.2)
    assert result["reward_shape"] == "bimodal"
    assert result["reward_tau"] == 0.2
    assert result["gate"] == pytest.approx(gate)
    assert result["reward"] == pytest.approx(0.7 + 0.8 * gate)


class BaselinePlanRunner:
    """Runs a baseline launcher's plan mode and parses its emitted plan."""

    @staticmethod
    def run(
        launcher: Path, tmp_path: Path, ambient: dict[str, str]
    ) -> dict[str, str]:
        env = {
            key: value
            for key, value in os.environ.items()
            if key
            not in {
                "PLAN_ONLY",
                "CYGNUS_REWARD_SHAPE",
                "CYGNUS_REWARD_TAU",
            }
        }
        env.update(
            {
                "PLAN_ONLY": "1",
                "RUN_NAME": "plan-contract",
                "PROJECT_ROOT": str(tmp_path / "project"),
                "CKPT_ROOT": str(tmp_path / "ckpt"),
                "MODEL_PATH": str(tmp_path / "model"),
                "DATA_DIR": str(tmp_path / "data"),
                "PYTHON_BIN": sys.executable,
                "GRPO_LOG_TEE": "0",
                "RLCR_LOG_TEE": "0",
                "RUBRIC_LOG_TEE": "0",
            }
        )
        env.update(ambient)
        result = subprocess.run(
            ["bash", str(launcher)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        plan: dict[str, str] = {}
        for line in result.stdout.splitlines():
            if line.startswith("PLAN "):
                key, _, value = line[len("PLAN "):].partition("=")
                plan[key] = value
        return plan


def test_the_default_single_run_plan_pins_the_paper_shape_despite_ambient_env(
    tmp_path,
):
    observation = PlanRunner(LAUNCHER).observe(
        tmp_path,
        ambient={
            "CYGNUS_REWARD_SHAPE": "bimodal",
            "CYGNUS_REWARD_TAU": "0.3",
        },
    )

    assert observation.returncode == 0, observation.stderr
    assert observation.plan["reward_arm"] == ""
    assert observation.plan["reward_shape"] == "paper"
    assert observation.plan["reward_tau"] == ""
    assert observation.recipe_lines == GrpoRecipe.load(RECIPE_PATH).overrides()
    assert observation.plan["arm_record"] == ""
    assert not list((tmp_path / "ckpt").rglob("arm_deployment-*.json"))
    result = AdapterProbe.run(tmp_path, observation.plan)
    assert result["reward_shape"] == "paper"
    assert result["reward_tau"] is None
    assert result["reward"] == pytest.approx(1.48)


@pytest.mark.parametrize("launcher", BASELINES, ids=lambda path: path.name)
def test_every_baseline_launcher_plan_pins_the_paper_shape_despite_ambient_env(
    launcher, tmp_path
):
    plan = BaselinePlanRunner.run(
        launcher,
        tmp_path,
        ambient={
            "CYGNUS_REWARD_SHAPE": "bimodal",
            "CYGNUS_REWARD_TAU": "0.3",
        },
    )

    assert plan["reward_shape"] == "paper"
    assert plan["reward_tau"] == ""
    result = AdapterProbe.run(tmp_path, plan)
    assert result["reward_shape"] == "paper"
    assert result["reward_tau"] is None
    assert result["reward"] == pytest.approx(1.48)


def test_the_two_arms_share_one_record_directory_and_compare(tmp_path):
    record_dir = tmp_path / "ckpt" / "arm-records"
    runner = PlanRunner(LAUNCHER)

    paper = runner.observe(
        tmp_path, arm="a", record_dir=record_dir, run_name="arm-a"
    )
    bimodal = runner.observe(
        tmp_path, arm="b", tau="0.2", record_dir=record_dir, run_name="arm-b"
    )

    PlanContract.assert_arm_plan(paper, arm="a", shape="paper", tau=None)
    PlanContract.assert_arm_plan(bimodal, arm="b", shape="bimodal", tau="0.2")
    assert "ARM SYMMETRY OK" in bimodal.stdout
    assert "skipping cross-arm comparison" not in bimodal.stdout
    assert sorted(path.name for path in record_dir.iterdir()) == [
        "arm_deployment-a.json",
        "arm_deployment-b.json",
    ]
    assert not list(paper.run_dir.glob("arm_deployment-*.json"))
    assert not list(bimodal.run_dir.glob("arm_deployment-*.json"))


def test_a_diverging_second_arm_fails_the_plan_precheck(tmp_path):
    record_dir = tmp_path / "ckpt" / "arm-records"
    runner = PlanRunner(LAUNCHER)
    first = runner.observe(
        tmp_path, arm="a", record_dir=record_dir, run_name="arm-a"
    )
    assert first.returncode == 0, first.stderr

    second = runner.observe(
        tmp_path,
        arm="b",
        tau="0.2",
        record_dir=record_dir,
        run_name="arm-b",
        ambient={"MODEL_PATH": str(tmp_path / "other-model")},
    )

    assert second.returncode == 2
    assert "model_path" in second.stderr
    assert not (record_dir / "arm_deployment-b.json").exists()


class MutationFixture:
    """Builds a temporary launcher copy with one production path disconnected.

    The copy lives in a temporary repository root whose configs, package, and
    helper scripts are symlinks to the real repository, so the mutated copy
    still runs the real production commands. Only the launcher under test is
    changed; the components keep their normal behavior.
    """

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path

    def make_launcher(self, mutate) -> tuple[Path, Path]:
        repo = self.tmp_path / "mutated-repo"
        scripts = repo / "scripts"
        scripts.mkdir(parents=True)
        source = LAUNCHER.read_text(encoding="utf-8")
        mutated = mutate(source)
        assert mutated != source, "mutation did not change the launcher"
        launcher = scripts / LAUNCHER.name
        launcher.write_text(mutated, encoding="utf-8")
        for name in (
            "render_verl_recipe.py",
            "check_arm_symmetry.py",
            "source_revision.sh",
            "apply_dcu_patches.sh",
            "report_rubric_rlcr_run.py",
        ):
            (scripts / name).symlink_to(ROOT / "scripts" / name)
        (repo / "configs").symlink_to(ROOT / "configs")
        (repo / "cygnus").symlink_to(ROOT / "cygnus")
        return launcher, repo

    @staticmethod
    def run_component(
        command: list[str], env: dict[str, str] | None = None
    ):
        return subprocess.run(
            command,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT), **(env or {})},
            capture_output=True,
            text=True,
            check=False,
        )


def test_disconnecting_the_exported_reward_shape_fails_the_contract(tmp_path):
    def mutate(source: str) -> str:
        return source.replace(
            'export CYGNUS_REWARD_SHAPE="${REWARD_SHAPE}"',
            ": # disconnected reward shape export",
        )

    launcher, repo = MutationFixture(tmp_path).make_launcher(mutate)
    record_dir = tmp_path / "ckpt" / "arm-records"
    observation = PlanRunner(launcher).observe(
        tmp_path, arm="b", tau="0.3", record_dir=record_dir
    )

    # The launcher still runs, but the exported shape is gone.
    assert observation.returncode == 0, observation.stderr
    assert observation.plan["reward_shape"] != "bimodal"
    with pytest.raises(AssertionError):
        PlanContract.assert_arm_plan(observation, arm="b", shape="bimodal", tau="0.3")

    # The component still renders the arm correctly on its own.
    rendered = MutationFixture.run_component(
        [
            sys.executable,
            str(repo / "scripts" / "render_verl_recipe.py"),
            str(RECIPE_PATH),
            "--arm",
            "b",
            "--reward-tau",
            "0.3",
        ]
    )
    assert rendered.returncode == 0, rendered.stderr
    assert f"{SHAPE_OVERRIDE}=bimodal" in rendered.stdout.splitlines()
    assert f'{TAU_OVERRIDE}="0.3"' in rendered.stdout.splitlines()


def test_disconnecting_the_arm_record_call_fails_the_contract(tmp_path):
    def mutate(source: str) -> str:
        return source.replace(
            'record_arm_deployment() {\n    if [[ -n "${REWARD_ARM}" ]]; then',
            'record_arm_deployment() {\n    if false; then',
        )

    launcher, repo = MutationFixture(tmp_path).make_launcher(mutate)
    record_dir = tmp_path / "ckpt" / "arm-records"
    observation = PlanRunner(launcher).observe(
        tmp_path, arm="b", tau="0.3", record_dir=record_dir
    )

    assert observation.returncode == 0, observation.stderr
    assert observation.record is None
    assert not (record_dir / "arm_deployment-b.json").exists()
    with pytest.raises(AssertionError):
        PlanContract.assert_arm_plan(observation, arm="b", shape="bimodal", tau="0.3")

    # The precheck component still records the arm correctly on its own.
    component_dir = tmp_path / "component-records"
    component_dir.mkdir()
    recorded = MutationFixture.run_component(
        [
            sys.executable,
            str(repo / "scripts" / "check_arm_symmetry.py"),
            "record",
            "--arm",
            "b",
            "--recipe",
            str(RECIPE_PATH),
            "--model-path",
            str(tmp_path / "model"),
            "--data-dir",
            str(tmp_path / "data"),
            "--rollout-n",
            "32",
            "--record-dir",
            str(component_dir),
            "--reward-shape",
            "bimodal",
            "--reward-tau",
            "0.3",
        ]
    )
    assert recorded.returncode == 0, recorded.stderr
    saved = json.loads(
        (component_dir / "arm_deployment-b.json").read_text(encoding="utf-8")
    )
    assert saved["reward_shape"] == "bimodal"
    assert saved["reward_tau"] == 0.3


def test_disconnecting_the_recipe_selection_fails_the_contract(tmp_path):
    def mutate(source: str) -> str:
        return source.replace(
            '"${RECIPE_PATH}" "${RECIPE_MODE_ARGS[@]}" "${REWARD_ARGS[@]}" > "${RECIPE_RENDER}"',
            '"${RECIPE_PATH}" "${RECIPE_MODE_ARGS[@]}" > "${RECIPE_RENDER}"',
        )

    launcher, repo = MutationFixture(tmp_path).make_launcher(mutate)
    record_dir = tmp_path / "ckpt" / "arm-records"
    observation = PlanRunner(launcher).observe(
        tmp_path, arm="b", tau="0.3", record_dir=record_dir
    )

    assert observation.returncode == 0, observation.stderr
    assert observation.recipe_lines == GrpoRecipe.load(RECIPE_PATH).overrides()
    with pytest.raises(AssertionError):
        PlanContract.assert_arm_plan(observation, arm="b", shape="bimodal", tau="0.3")

    # The render component still selects the arm when called directly.
    rendered = MutationFixture.run_component(
        [
            sys.executable,
            str(repo / "scripts" / "render_verl_recipe.py"),
            str(RECIPE_PATH),
            "--arm",
            "b",
            "--reward-tau",
            "0.3",
        ]
    )
    assert rendered.returncode == 0, rendered.stderr
    assert rendered.stdout.splitlines()[-2:] == [
        f"{SHAPE_OVERRIDE}=bimodal",
        f'{TAU_OVERRIDE}="0.3"',
    ]


def test_disconnecting_a_baseline_reward_shape_export_fails_the_contract(
    tmp_path,
):
    baseline = BASELINES[0]

    def mutate(source: str) -> str:
        return source.replace(
            "export CYGNUS_REWARD_SHAPE=paper",
            ": # disconnected reward shape export",
        )

    repo = tmp_path / "mutated-repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    source = baseline.read_text(encoding="utf-8")
    mutated = mutate(source)
    assert mutated != source
    launcher = scripts / baseline.name
    launcher.write_text(mutated, encoding="utf-8")
    (repo / "configs").symlink_to(ROOT / "configs")
    (repo / "cygnus").symlink_to(ROOT / "cygnus")

    plan = BaselinePlanRunner.run(
        launcher,
        tmp_path,
        ambient={
            "CYGNUS_REWARD_SHAPE": "bimodal",
            "CYGNUS_REWARD_TAU": "0.3",
        },
    )

    # The ambient shape now leaks through the disconnected export.
    assert plan["reward_shape"] == "bimodal"
    assert plan["reward_tau"] == ""
    with pytest.raises(AssertionError):
        PlanContract.assert_paper_plan(plan)

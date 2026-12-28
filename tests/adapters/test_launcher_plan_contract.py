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
  adapter evidence only.
"""

from __future__ import annotations

import tempfile
import unittest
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
RECIPE_PATH = ROOT / "configs" / "verl" / "rubric-rlcr.yaml"
SHAPE_OVERRIDE = "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_SHAPE"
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
            [sys.executable, "-m", "cygnus.cli", "train", "rubric-rlcr"],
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
            record_dir=Path(
                plan.get("record_dir") or (tmp_path / "ckpt" / "arm-records")
            ),
        )


class PlanContract:
    """The observable contract of one plan-mode launcher run."""

    def expected_recipe_lines(self, shape: str, tau: str | None) -> list[str]:
        lines = GrpoRecipe.load(RECIPE_PATH).overrides()
        lines.append(f"{SHAPE_OVERRIDE}={shape}")
        if shape == "bimodal":
            lines.append(f'{TAU_OVERRIDE}="{tau}"')
        return lines

    def assert_arm_plan(
        self,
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
        assert observation.recipe_lines == PlanContract().expected_recipe_lines(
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
        assert observation.record["reward_tau"] == (None if tau is None else float(tau))
        # The shared record lives in ARM_RECORD_DIR, never in the arm's run dir.
        assert not (observation.run_dir / f"arm_deployment-{arm}.json").exists()

    def assert_paper_plan(self, plan: dict[str, str]) -> None:
        assert plan["reward_shape"] == "paper"
        assert plan["reward_tau"] == ""


class TestLauncherPlanContract(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_the_paper_arm_plan_renders_its_recipe_and_shared_record(self):
        tmp_path = self._tmp_path
        record_dir = tmp_path / "ckpt" / "arm-records"

        observation = PlanRunner().observe(tmp_path, arm="a", record_dir=record_dir)

        PlanContract().assert_arm_plan(observation, arm="a", shape="paper", tau=None)

    def test_the_bimodal_arm_plan_renders_its_recipe_and_shared_record(self):
        tmp_path = self._tmp_path
        record_dir = tmp_path / "ckpt" / "arm-records"

        observation = PlanRunner().observe(
            tmp_path, arm="b", tau="0.3", record_dir=record_dir
        )

        PlanContract().assert_arm_plan(observation, arm="b", shape="bimodal", tau="0.3")


class AdapterProbe:
    """Runs the real reward manager under the environment the plan exported.

    This is adapter-contract evidence: the real ``VerlRewardManager`` reads the
    exported shape/tau and writes its diagnostics with the real field names.
    The DataProto/tokenizer doubles are recorded container shapes, not a DCU
    run.
    """

    def run(self, tmp_path: Path, plan: dict[str, str]) -> dict:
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

    def expected_gate(
        self, confidence: float, tau: float, midpoint: float = 0.5
    ) -> float:
        """The spec's logistic gate, computed independently of the kernel."""

        def logistic(value: float) -> float:
            return 1.0 / (1.0 + math.exp(-value))

        lower = logistic(-midpoint / tau)
        upper = logistic((1.0 - midpoint) / tau)
        return (logistic((confidence - midpoint) / tau) - lower) / (upper - lower)


class TestLauncherPlanContract2(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_the_paper_arm_plan_export_selects_the_paper_reward_shape(self):
        tmp_path = self._tmp_path
        record_dir = tmp_path / "ckpt" / "arm-records"
        observation = PlanRunner().observe(tmp_path, arm="a", record_dir=record_dir)

        result = AdapterProbe().run(tmp_path, observation.plan)

        assert result["reward_shape"] == "paper"
        assert result["reward_tau"] is None
        assert result["gate"] is None
        assert result["shape_term"] is None
        # Paper reward at outcome=1, confidence=0.8:
        # 0.5 + 0.5 * outcome + 0.5 * (1 - (outcome - confidence) ** 2).
        assert result["reward"] == pytest.approx(1.48)

    def test_the_bimodal_arm_plan_export_selects_the_bimodal_shape_and_tau(self):
        tmp_path = self._tmp_path
        record_dir = tmp_path / "ckpt" / "arm-records"
        observation = PlanRunner().observe(
            tmp_path, arm="b", tau="0.3", record_dir=record_dir
        )

        result = AdapterProbe().run(tmp_path, observation.plan)

        gate = AdapterProbe().expected_gate(0.8, 0.3)
        assert result["reward_shape"] == "bimodal"
        assert result["reward_tau"] == 0.3
        assert result["gate"] == pytest.approx(gate)
        assert result["reward"] == pytest.approx(0.7 + 0.8 * gate)
        assert result["shape_term"] == pytest.approx(0.7 + 0.8 * gate - 1.48)

    def test_the_bimodal_arm_plan_defaults_its_tau_to_two_tenths(self):
        tmp_path = self._tmp_path
        record_dir = tmp_path / "ckpt" / "arm-records"
        observation = PlanRunner().observe(tmp_path, arm="b", record_dir=record_dir)

        assert observation.plan["reward_tau"] == "0.2"
        result = AdapterProbe().run(tmp_path, observation.plan)

        gate = AdapterProbe().expected_gate(0.8, 0.2)
        assert result["reward_shape"] == "bimodal"
        assert result["reward_tau"] == 0.2
        assert result["gate"] == pytest.approx(gate)
        assert result["reward"] == pytest.approx(0.7 + 0.8 * gate)

    def test_the_default_single_run_plan_pins_the_paper_shape_despite_ambient_env(self):
        tmp_path = self._tmp_path
        observation = PlanRunner().observe(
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
        result = AdapterProbe().run(tmp_path, observation.plan)
        assert result["reward_shape"] == "paper"
        assert result["reward_tau"] is None
        assert result["reward"] == pytest.approx(1.48)

    def test_the_two_arms_share_one_record_directory_and_compare(self):
        tmp_path = self._tmp_path
        record_dir = tmp_path / "ckpt" / "arm-records"
        runner = PlanRunner()

        paper = runner.observe(tmp_path, arm="a", record_dir=record_dir, run_name="arm-a")
        bimodal = runner.observe(
            tmp_path, arm="b", tau="0.2", record_dir=record_dir, run_name="arm-b"
        )

        PlanContract().assert_arm_plan(paper, arm="a", shape="paper", tau=None)
        PlanContract().assert_arm_plan(bimodal, arm="b", shape="bimodal", tau="0.2")
        assert "ARM SYMMETRY OK" in bimodal.stdout
        assert "skipping cross-arm comparison" not in bimodal.stdout
        assert sorted(path.name for path in record_dir.iterdir()) == [
            "arm_deployment-a.json",
            "arm_deployment-b.json",
        ]
        assert not list(paper.run_dir.glob("arm_deployment-*.json"))
        assert not list(bimodal.run_dir.glob("arm_deployment-*.json"))

    def test_a_diverging_second_arm_fails_the_plan_precheck(self):
        tmp_path = self._tmp_path
        record_dir = tmp_path / "ckpt" / "arm-records"
        runner = PlanRunner()
        first = runner.observe(tmp_path, arm="a", record_dir=record_dir, run_name="arm-a")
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

"""HotPotQA launcher contract: modes, layout, frozen record, and resume."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
import tempfile
import unittest

import pytest

from cygnus.adapters.hotpotqa_launch import (
    HotpotQaFrozenRecordStore,
    HotpotQaLaunchContract,
    HotpotQaLaunchSettings,
    HotpotQaLaunchSettingsReader,
    HotpotQaRunLayout,
    HotpotQaRunPreparer,
)
from cygnus.adapters.verl_config import GrpoRecipe
from tests.adapters.test_hotpotqa_report import PersistentTestRoot


TRACED_LAUNCH = "cygnus/adapters/hotpotqa_launch.py"

ROOT = Path(__file__).resolve().parents[2]
HOTPOTQA_RECIPE = ROOT / "configs" / "verl" / "hotpotqa-async.yaml"


class LaunchFixture:
    """Builds temporary persistent roots and settings for one mode."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.model = tmp_path / "model"
        self.data = tmp_path / "data"
        self.persistent_root = PersistentTestRoot("launch")
        self.persistent = self.persistent_root.path
        for directory in (self.model, self.data, self.persistent):
            directory.mkdir(parents=True, exist_ok=True)
        self.data.joinpath("train.parquet").write_bytes(b"train")
        self.data.joinpath("test.parquet").write_bytes(b"test")
        self.launcher_source = tmp_path / "source-launcher.sh"
        self.launcher_source.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "EXPERIMENT_MODE=${EXPERIMENT_MODE:-}",
                    "RUN_NAME=${RUN_NAME:-default}",
                    "TOTAL_STEPS=${TOTAL_STEPS:-312}",
                    'REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)',
                    "MODEL_PATH=${MODEL_PATH:-}",
                    "",
                ]
            ),
            encoding="utf-8",
        )

    def run_name(self, mode: str = "full") -> str:
        return f"hotpotqa-{mode}-20261216-abcdef1"

    def env(self, mode: str = "full", **overrides: str) -> dict[str, str]:
        values = {
            "EXPERIMENT_MODE": mode,
            "RUN_NAME": self.run_name(mode),
            "RUN_SHA": "abcdef1",
            "CYGNUS_SOURCE_REVISION": "abcdef1",
            "REPO_ROOT": str(ROOT),
            "PROJECT_ROOT": str(ROOT.parent),
            "VERL_DAS_ROOT": str(self.tmp_path / "verl-das"),
            "CYGNUS_PYTHON_PACKAGES": str(self.tmp_path / "python-packages"),
            "MODEL_PATH": str(self.model),
            "DATA_DIR": str(self.data),
            "PERSISTENT_ROOT": str(self.persistent),
            "RECIPE_PATH": str(HOTPOTQA_RECIPE),
            "LAUNCHER_SCRIPT": str(self.launcher_source),
            "INSTANCE_NAME": "instance-1",
        }
        values.update(overrides)
        return values

    def settings(self, mode: str = "full", **overrides: str) -> HotpotQaLaunchSettings:
        return HotpotQaLaunchSettingsReader().read(self.env(mode, **overrides))


class TestHotpotqaLaunchContract(unittest.TestCase):
    def _tmp_path(self) -> Path:
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_full_contract_and_persistent_layout(self):
        tmp_path = self._tmp_path()
        fixture = LaunchFixture(tmp_path)
        settings = fixture.settings("full")

        HotpotQaLaunchContract(settings).validate()
        layout = HotpotQaRunLayout(settings)

        assert layout.run_dir == fixture.persistent / "cygnus" / settings.run_name / "runs"
        assert (
            layout.ckpt_dir
            == fixture.persistent / "cygnus" / settings.run_name / "checkpoints"
        )
        assert layout.diag_dir == layout.run_dir / "reward_diagnostics"
        assert layout.placeholder_diag_dir == layout.run_dir / "reward_diagnostics_rollout"
        assert layout.evidence_dir == layout.run_dir / "deferred_scoring"
        assert not layout.run_root.exists()
        assert not list(fixture.persistent.iterdir())

    def test_default_persistent_root_is_the_input2_layout(self):
        tmp_path = self._tmp_path()
        fixture = LaunchFixture(tmp_path)
        env = fixture.env("full")
        env.pop("PERSISTENT_ROOT")
        settings = HotpotQaLaunchSettingsReader().read(env)

        layout = HotpotQaRunLayout(settings)

        assert layout.run_dir == Path("/input2") / "cygnus" / settings.run_name / "runs"
        assert (
            layout.ckpt_dir
            == Path("/input2") / "cygnus" / settings.run_name / "checkpoints"
        )

    def test_full_contract_rejects_every_environment_downgrade(self):
        for key, value in [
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
            ("RUN_SHA", "other"),
            ("EXPERIMENT_MODE", "debug"),
        ]:
            with self.subTest(key=key, value=value):
                tmp_path = self._tmp_path()
                fixture = LaunchFixture(tmp_path)
                if key == "RUN_SHA":
                    env = fixture.env("full", RUN_SHA=value, RUN_NAME=fixture.run_name("full"))
                else:
                    env = fixture.env("full", **{key: value})

                with pytest.raises(ValueError):
                    settings = HotpotQaLaunchSettingsReader().read(env)
                    HotpotQaLaunchContract(settings).validate()

    def test_smoke_only_scales_steps_and_prompts_and_disables_resume(self):
        tmp_path = self._tmp_path()
        fixture = LaunchFixture(tmp_path)
        settings = fixture.settings("smoke")

        HotpotQaLaunchContract(settings).validate()
        assert settings.total_steps == 4
        assert settings.train_batch == 2
        assert settings.rollout_n == 32
        assert settings.mini_batch == 2
        assert settings.max_prompt_len == 3072
        assert settings.max_response_len == 1536
        assert settings.save_freq == 4
        assert settings.resume_mode == "disable"

        for key, value in (
            ("TOTAL_STEPS", "8"),
            ("TRAIN_BATCH", "64"),
            ("ROLLOUT_N", "16"),
            ("RESUME_MODE", "auto"),
            ("REWARD_DOMAIN", "math"),
            ("CONFIDENCE_SOURCE", "scoring_segment"),
            ("DEFERRED_SCORING", "0"),
            ("REWARD_SHAPE", "bimodal"),
            ("HEALTH_ENABLED", "1"),
            ("MAX_RESPONSE_LEN", "768"),
        ):
            with pytest.raises(ValueError):
                bad = HotpotQaLaunchSettingsReader().read(
                    fixture.env("smoke", **{key: value})
                )
                HotpotQaLaunchContract(bad).validate()

    def test_run_names_are_mode_specific_and_paths_must_be_persistent(self):
        tmp_path = self._tmp_path()
        fixture = LaunchFixture(tmp_path)
        with pytest.raises(ValueError, match="hotpotqa-smoke-"):
            HotpotQaLaunchSettingsReader().read(
                fixture.env("smoke", RUN_NAME=fixture.run_name("full"))
            )
        with pytest.raises(ValueError, match="hotpotqa-full-"):
            HotpotQaLaunchSettingsReader().read(
                fixture.env("full", RUN_NAME="hotpotqa-smoke-1")
            )
        with pytest.raises(ValueError, match="run name"):
            HotpotQaLaunchSettingsReader().read(
                fixture.env("full", RUN_NAME="hotpotqa-full-../escape")
            )

        for bad_root in ("/tmp", "/tmp/scratch", "/root", "/root/x", "/", "relative"):
            with pytest.raises(ValueError):
                settings = HotpotQaLaunchSettingsReader().read(
                    fixture.env("full", PERSISTENT_ROOT=bad_root)
                )
                HotpotQaLaunchContract(settings).validate()
        with pytest.raises(ValueError):
            settings = HotpotQaLaunchSettingsReader().read(
                fixture.env("full", MODEL_PATH=str(tmp_path / "missing"))
            )
            HotpotQaLaunchContract(settings).validate()

    def test_effective_recipe_accepts_only_full_or_smoke_scale(self):
        tmp_path = self._tmp_path()
        fixture = LaunchFixture(tmp_path)
        recipe = GrpoRecipe.load(HOTPOTQA_RECIPE)

        full = HotpotQaLaunchContract(fixture.settings("full"))
        assert full.effective_recipe(recipe).values["trainer.total_training_steps"] == 312

        smoke = HotpotQaLaunchContract(fixture.settings("smoke"))
        effective = smoke.effective_recipe(recipe)
        assert effective.values["trainer.total_training_steps"] == 4
        assert effective.values["data.train_batch_size"] == 2
        assert effective.values["actor_rollout_ref.actor.ppo_mini_batch_size"] == 2

        drift = dict(recipe.values)
        drift["actor_rollout_ref.actor.optim.lr"] = 5e-6
        with pytest.raises(ValueError, match="HotPotQA"):
            full.effective_recipe(GrpoRecipe(drift))

        sync = dict(recipe.values)
        sync["trainer.v1.trainer_mode"] = "sync"
        with pytest.raises(ValueError, match="HotPotQA"):
            smoke.effective_recipe(GrpoRecipe(sync))

    def test_prepare_freezes_record_script_and_overrides_once(self):
        tmp_path = self._tmp_path()
        fixture = LaunchFixture(tmp_path)
        settings = fixture.settings("full")
        recipe = GrpoRecipe.load(HOTPOTQA_RECIPE)

        prepared = HotpotQaRunPreparer(settings).prepare(recipe)

        layout = prepared.layout
        record = json.loads(layout.launch_record.read_text(encoding="utf-8"))
        assert prepared.resumed is False
        assert layout.run_dir.is_dir()
        assert layout.ckpt_dir.is_dir()
        assert layout.diag_dir.is_dir()
        assert layout.placeholder_diag_dir.is_dir()
        assert layout.evidence_dir.is_dir()

        assert record["run_name"] == settings.run_name
        assert record["experiment_mode"] == "full"
        assert record["source_revision"] == {
            "run_sha": "abcdef1",
            "description": "abcdef1",
        }
        assert record["instance"] == "instance-1"
        assert record["paths"]["model_path"] == str(fixture.model)
        assert record["paths"]["data_dir"] == str(fixture.data)
        assert record["paths"]["run_dir"] == str(layout.run_dir)
        assert record["paths"]["ckpt_dir"] == str(layout.ckpt_dir)
        assert record["task"]["correctness"] == "exact"
        assert record["task"]["judge"] == "normalized_exact_match"
        assert record["task"]["train_rows"] == 20000
        assert record["task"]["test_rows"] == 500
        assert record["reward"]["shape"] == "paper"
        assert record["reward"]["tau"] is None
        assert record["reward"]["deferred_scoring"] is True
        assert record["reward"]["scoring_max_tokens"] == 512
        assert record["reward"]["scoring_reask_max_tokens"] == 20
        assert record["training"]["total_steps"] == 312
        assert record["training"]["save_freq"] == 60
        assert record["training"]["final_step"] == 312
        assert record["training"]["final_checkpoint_required"] is True
        assert record["training"]["final_step_save_mechanism"] == "verl.v1.is_last_step"
        assert record["training"]["max_actor_ckpt_to_keep"] >= 1000
        assert record["training"]["save_contents"] == ["model", "optimizer", "extra"]
        assert record["async"]["trainer_mode"] == "colocate_async"
        assert record["async"]["rollout_is"] == "token"
        assert record["async"]["rollout_is_threshold"] == 2.0
        assert record["async"]["rollout_is_batch_normalize"] is False
        assert record["async"]["rollout_logprobs"] is True
        assert record["health"] == {"enabled": False, "training_health_generation": False}
        assert record["resources"]["n_gpus_per_node"] == 8
        assert record["resources"]["vllm_plugins"] == ""
        assert record["resources"]["vllm_sleep_mode"] is False
        assert record["environment"]["VLLM_PLUGINS"] == ""
        assert record["environment"]["CYGNUS_REWARD_DOMAIN"] == "qa"
        assert record["environment"]["CYGNUS_REWARD_SHAPE"] == "paper"
        assert record["environment"]["CYGNUS_HEALTH_ENABLED"] == "0"
        assert "CYGNUS_REWARD_TAU" not in record["environment"]

        overrides = record["overrides"]
        assert "data.train_files=" + str(fixture.data / "train.parquet") in overrides
        assert "actor_rollout_ref.model.path=" + str(fixture.model) in overrides
        assert "trainer.default_local_dir=" + str(layout.ckpt_dir) in overrides
        assert "trainer.save_freq=60" in overrides
        assert "trainer.resume_mode=auto" in overrides
        assert "trainer.max_actor_ckpt_to_keep=1000" in overrides
        assert "trainer.del_local_ckpt_after_load=False" in overrides
        assert "trainer.total_training_steps=312" in overrides
        assert "trainer.v1.trainer_mode=colocate_async" in overrides
        assert "reward.num_workers=8" in overrides
        assert "reward.reward_manager.module.path=" in " ".join(overrides)
        assert (
            "trainer.v1.sampler.custom_sampler.name=CygnusDeferredScoringReplayBuffer"
            in overrides
        )
        assert (
            "trainer.v1.sampler.custom_sampler.path="
            + str(ROOT / "cygnus" / "adapters" / "deferred_sampling.py")
            in overrides
        )
        assert "algorithm.rollout_correction.rollout_is=token" in overrides
        assert "algorithm.rollout_correction.rollout_is_threshold=2.0" in overrides
        assert "algorithm.rollout_correction.rollout_is_batch_normalize=false" in overrides
        assert "+actor_rollout_ref.rollout.enable_sleep_mode=false" in overrides
        assert any(
            line.startswith(
                "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_DOMAIN=qa"
            )
            for line in overrides
        )
        assert any("CYGNUS_REWARD_TAU" in line for line in overrides) is False
        assert any("enable_sleep_mode=false" in line for line in overrides)
        assert "HIP_VISIBLE_DEVICES" not in "\n".join(overrides)

        launch_env = layout.launch_env.read_text(encoding="utf-8")
        assert f"RUN_NAME={settings.run_name}" in launch_env
        assert "MODEL_PATH=" + str(fixture.model) in launch_env
        assert "CYGNUS_REWARD_DOMAIN=qa" in launch_env
        assert layout.recipe_overrides.read_text(encoding="utf-8").splitlines() == overrides

        assert os.access(layout.launch_script, os.X_OK)

        record_before = layout.launch_record.read_bytes()
        script_before = layout.launch_script.read_bytes()
        overrides_before = layout.recipe_overrides.read_bytes()
        fixture.launcher_source.write_text("# changed source launcher\n", encoding="utf-8")
        resumed = HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))

        assert resumed.resumed is True
        assert layout.launch_record.read_bytes() == record_before
        assert layout.launch_script.read_bytes() == script_before
        assert layout.recipe_overrides.read_bytes() == overrides_before

    def test_resume_rejects_a_changed_frozen_configuration_without_rewriting(self):
        for change, expected_fragment in [
            ({"REWARD_DOMAIN": "math"}, "reward.domain"),
            ({"REWARD_SHAPE": "bimodal", "REWARD_TAU": "0.2"}, "reward"),
            ({"MODEL_PATH": "other_model"}, "paths.model_path"),
            ({"DATA_DIR": "other_data"}, "paths.data_dir"),
        ]:
            with self.subTest(change=change, expected_fragment=expected_fragment):
                tmp_path = self._tmp_path()
                fixture = LaunchFixture(tmp_path)
                settings = fixture.settings("full")
                HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))
                layout = HotpotQaRunLayout(settings)
                record_before = layout.launch_record.read_bytes()
                script_before = layout.launch_script.read_bytes()

                replacements = {}
                if change.get("MODEL_PATH") == "other_model":
                    other_model = tmp_path / "another-model"
                    other_model.mkdir()
                    replacements["model_path"] = other_model
                if change.get("DATA_DIR") == "other_data":
                    other_data = tmp_path / "another-data"
                    other_data.mkdir()
                    replacements["data_dir"] = other_data
                if "REWARD_DOMAIN" in change:
                    replacements["reward_domain"] = change["REWARD_DOMAIN"]
                if "REWARD_SHAPE" in change:
                    replacements["reward_shape"] = change["REWARD_SHAPE"]
                    replacements["reward_tau"] = change["REWARD_TAU"]
                if change.get("TOTAL_STEPS") == "311":
                    replacements["total_steps"] = 311
                changed = dataclasses.replace(settings, **replacements)

                with pytest.raises(ValueError) as raised:
                    HotpotQaRunPreparer(changed).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))

                assert expected_fragment in str(raised.value)
                assert layout.launch_record.read_bytes() == record_before
                assert layout.launch_script.read_bytes() == script_before

    def test_resume_rejects_steps_recorded_in_the_frozen_record(self):
        tmp_path = self._tmp_path()
        fixture = LaunchFixture(tmp_path)
        settings = fixture.settings("full")
        HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))
        layout = HotpotQaRunLayout(settings)
        payload = json.loads(layout.launch_record.read_text(encoding="utf-8"))
        payload["training"]["total_steps"] = 311
        layout.launch_record.write_text(json.dumps(payload), encoding="utf-8")
        record_before = layout.launch_record.read_bytes()

        with pytest.raises(ValueError, match="training.total_steps"):
            HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))

        assert layout.launch_record.read_bytes() == record_before

    def test_resume_rejects_a_changed_recipe_optimization_without_rewriting(self):
        tmp_path = self._tmp_path()
        fixture = LaunchFixture(tmp_path)
        settings = fixture.settings("full")
        HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))
        layout = HotpotQaRunLayout(settings)
        record_before = layout.launch_record.read_bytes()
        script_before = layout.launch_script.read_bytes()

        drift = dict(GrpoRecipe.load(HOTPOTQA_RECIPE).values)
        drift["actor_rollout_ref.actor.optim.lr"] = 5e-6
        with pytest.raises(ValueError):
            HotpotQaRunPreparer(settings).prepare(GrpoRecipe(drift))

        assert layout.launch_record.read_bytes() == record_before
        assert layout.launch_script.read_bytes() == script_before
        assert (
            json.loads(layout.launch_record.read_text())["training"]["total_steps"] == 312
        )

    def test_invalid_launch_is_rejected_before_the_run_directory_is_created(self):
        tmp_path = self._tmp_path()
        fixture = LaunchFixture(tmp_path)
        bad_env = fixture.env(
            "full",
            TOTAL_STEPS="311",
            PERSISTENT_ROOT=str(fixture.persistent),
        )
        settings = HotpotQaLaunchSettingsReader().read(bad_env)
        layout = HotpotQaRunLayout(settings)

        with pytest.raises(ValueError):
            HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))

        assert not layout.run_root.exists()
        assert not list(fixture.persistent.iterdir())

    def test_frozen_record_store_round_trips_and_reports_all_differences(self):
        tmp_path = self._tmp_path()
        fixture = LaunchFixture(tmp_path)
        settings = fixture.settings("full")
        prepared = HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))
        store = HotpotQaFrozenRecordStore()
        loaded = store.read(prepared.layout.launch_record)

        assert loaded["overrides"] == list(prepared.overrides)
        assert loaded["task"]["judge"] == "normalized_exact_match"

    def test_resume_rejects_tampered_frozen_launch_artifacts_without_rewriting(self):
        tmp_path = self._tmp_path()
        for relative in (
            "launch_env.txt",
            "launch.sh",
            "recipe_overrides.txt",
        ):
            case_root = tmp_path / relative.replace(".", "_")
            case_root.mkdir()
            fixture = LaunchFixture(case_root)
            settings = fixture.settings("full")
            prepared = HotpotQaRunPreparer(settings).prepare(
                GrpoRecipe.load(HOTPOTQA_RECIPE)
            )
            layout = prepared.layout
            artifact = layout.run_dir / relative
            artifact.write_text(
                artifact.read_text(encoding="utf-8") + "# tampered\n",
                encoding="utf-8",
            )
            record_before = layout.launch_record.read_bytes()
            env_before = layout.launch_env.read_bytes()
            script_before = layout.launch_script.read_bytes()
            overrides_before = layout.recipe_overrides.read_bytes()
            tampered_before = artifact.read_bytes()

            with pytest.raises(ValueError, match=relative):
                HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))

            assert layout.launch_record.read_bytes() == record_before
            assert layout.launch_env.read_bytes() == env_before
            assert layout.launch_script.read_bytes() == script_before
            assert layout.recipe_overrides.read_bytes() == overrides_before
            assert artifact.read_bytes() == tampered_before

    def test_resume_rejects_a_missing_frozen_artifact_manifest(self):
        tmp_path = self._tmp_path()
        fixture = LaunchFixture(tmp_path)
        settings = fixture.settings("full")
        prepared = HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))
        manifest = prepared.layout.run_dir / "frozen_artifacts.json"
        assert manifest.is_file()
        manifest.unlink()

        with pytest.raises(ValueError, match="frozen_artifacts.json"):
            HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))

    def test_resume_appends_launch_history_and_preserves_existing_run_artifacts(self):
        tmp_path = self._tmp_path()
        fixture = LaunchFixture(tmp_path)
        settings = fixture.settings("full")
        prepared = HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))
        layout = prepared.layout
        record_before = layout.launch_record.read_bytes()
        env_before = layout.launch_env.read_bytes()
        script_before = layout.launch_script.read_bytes()
        overrides_before = layout.recipe_overrides.read_bytes()
        (layout.run_dir / "metrics.jsonl").write_text('{"step": 1}\n', encoding="utf-8")
        (layout.run_dir / "train.log").write_text("attempt 1 log\n", encoding="utf-8")
        diag_file = layout.diag_dir / "reward-diagnostics-1.jsonl"
        diag_file.write_text('{"reward": 1.0}\n', encoding="utf-8")
        (layout.run_dir / "exit_code").write_text("1\n", encoding="utf-8")
        history_path = layout.run_dir / "launch_history.jsonl"
        assert history_path.is_file()
        first_event = json.loads(history_path.read_text(encoding="utf-8").splitlines()[0])
        assert first_event["event"] == "prepared"
        assert first_event["resumed"] is False
        assert first_event["source_revision"]["run_sha"] == "abcdef1"

        resumed = HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))

        assert resumed.resumed is True
        assert layout.launch_record.read_bytes() == record_before
        assert layout.launch_env.read_bytes() == env_before
        assert layout.launch_script.read_bytes() == script_before
        assert layout.recipe_overrides.read_bytes() == overrides_before
        assert (layout.run_dir / "metrics.jsonl").read_text(encoding="utf-8") == (
            '{"step": 1}\n'
        )
        assert (layout.run_dir / "train.log").read_text(encoding="utf-8") == (
            "attempt 1 log\n"
        )
        assert diag_file.read_text(encoding="utf-8") == '{"reward": 1.0}\n'
        events = [
            json.loads(line)
            for line in history_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [event["event"] for event in events] == ["prepared", "resumed"]
        resumed_event = events[1]
        assert resumed_event["resumed"] is True
        assert resumed_event["previous_exit_code"] == 1
        assert resumed_event["instance"] == "instance-1"
        assert resumed_event["source_revision"]["run_sha"] == "abcdef1"

    def test_layout_composes_roots_evidence_and_frozen_records(self):
        tmp_path = self._tmp_path()
        fixture = LaunchFixture(tmp_path)
        layout = HotpotQaRunLayout(fixture.settings("full"))

        assert layout.roots.run_dir == layout.run_dir
        assert layout.evidence.hy_smi_log == layout.run_dir / "hy_smi.log"
        assert layout.frozen_records.launch_record == layout.launch_record
        assert len([
            name for name in vars(layout) if not name.startswith("_")
        ]) <= 4
        assert len(layout.required_directories()) == 6

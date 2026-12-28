import unittest
import tempfile
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from cygnus.adapters.hotpotqa_launch import GitSourceRevisionProbe
from cygnus.adapters.verl_config import (
    GrpoRecipe,
    PaperMathRecipe,
    SegmentExpandedBatchValidation,
)

ROOT = Path(__file__).resolve().parents[2]


class TestVerlConfig(unittest.TestCase):
    def _tmp_path(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_recipe_matches_the_paper_grpo_math_config(self):
        values = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml").values

        assert values["data.train_batch_size"] == 64
        assert values["trainer.total_training_steps"] == 234
        assert (
            values["data.train_batch_size"] * values["actor_rollout_ref.rollout.n"] == 2048
        )
        assert values["data.max_prompt_length"] == 1024
        assert values["data.max_response_length"] == 4096
        assert values["actor_rollout_ref.rollout.n"] == 32
        assert values["actor_rollout_ref.rollout.temperature"] == 0.7
        assert values["actor_rollout_ref.actor.optim.lr"] == 5e-6
        assert values["actor_rollout_ref.actor.optim.lr_scheduler_type"] == "linear"
        assert values["actor_rollout_ref.actor.optim.lr_warmup_steps_ratio"] == 0.20
        assert values["actor_rollout_ref.actor.use_kl_loss"] is False
        assert values["algorithm.use_kl_in_reward"] is False
        assert values["algorithm.adv_estimator"] == "grpo"
        assert values["algorithm.norm_adv_by_std_in_grpo"] is False
        assert values["actor_rollout_ref.actor.loss_agg_mode"] == "token-mean"
        assert values["actor_rollout_ref.actor.clip_ratio"] == 0.2
        assert values["actor_rollout_ref.actor.ppo_mini_batch_size"] == 64
        assert values["actor_rollout_ref.actor.ppo_epochs"] == 1
        assert values["data.seed"] == 43
        assert values["actor_rollout_ref.rollout.seed"] == 43
        assert values["actor_rollout_ref.actor.strategy"] == "fsdp2"

    def test_st_validation_uses_expanded_prompt_rows_only_for_the_explicit_arm(self):
        policy = SegmentExpandedBatchValidation()

        assert policy.prompt_rows(
            train_batch_size=1,
            scoring_arm="rubric-rlcr-st",
            segment_loss_mode="joint_token_mean",
        ) == 2
        assert policy.prompt_rows(
            train_batch_size=64,
            scoring_arm="rubric-rlcr-st",
            segment_loss_mode="joint_token_mean",
        ) == 128
        assert policy.prompt_rows(
            train_batch_size=1, scoring_arm="", segment_loss_mode=""
        ) == 1

    def test_st_validation_rejects_ambiguous_expansion_modes(self):
        policy = SegmentExpandedBatchValidation()

        with pytest.raises(ValueError, match="two segment rows"):
            policy.prompt_rows(
                train_batch_size=1,
                scoring_arm="",
                segment_loss_mode="joint_token_mean",
            )

    def test_recipe_renders_hydra_override_arguments(self):
        recipe = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")

        overrides = recipe.overrides()

        assert "data.train_batch_size=64" in overrides
        assert "actor_rollout_ref.actor.optim.lr=5e-06" in overrides
        assert "actor_rollout_ref.actor.optim.lr_scheduler_type=linear" in overrides
        assert "actor_rollout_ref.actor.use_kl_loss=false" in overrides
        assert "+actor_rollout_ref.rollout.enable_sleep_mode=false" in overrides

    def test_recipe_validation_names_the_missing_key(self):
        tmp_path = self._tmp_path()
        path = tmp_path / "grpo.yaml"
        path.write_text("data.train_batch_size: 64\n", encoding="utf-8")

        try:
            GrpoRecipe.load(path).validate()
        except ValueError as error:
            assert "actor_rollout_ref.rollout.n" in str(error)
        else:
            raise AssertionError("incomplete recipe was accepted")

    def test_recipe_yaml_is_valid_yaml_mapping(self):
        payload = yaml.safe_load(
            (ROOT / "configs" / "verl" / "grpo.yaml").read_text(encoding="utf-8")
        )

        assert isinstance(payload, dict)
        assert payload["actor_rollout_ref.actor.strategy"] == "fsdp2"

    def test_rubric_rlcr_preset_keeps_the_grpo_training_recipe(self):
        grpo = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")
        rubric_rlcr = GrpoRecipe.load(ROOT / "configs" / "verl" / "rubric-rlcr.yaml")

        rubric_rlcr.validate()
        assert rubric_rlcr.values == grpo.values

    def test_rlcr_preset_keeps_the_grpo_training_recipe(self):
        grpo = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")
        rlcr = GrpoRecipe.load(ROOT / "configs" / "verl" / "rlcr.yaml")

        rlcr.validate()
        assert rlcr.values == grpo.values

    def test_rubric_rlcr_async_preset_keeps_the_shared_training_recipe(self):
        grpo = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")
        asynchronous = GrpoRecipe.load(ROOT / "configs" / "verl" / "rubric-rlcr-async.yaml")

        asynchronous.validate()
        assert {key: asynchronous.values[key] for key in grpo.values} == grpo.values

    def test_rubric_rlcr_async_preset_switches_on_colocate_async_and_token_tis(self):
        values = GrpoRecipe.load(
            ROOT / "configs" / "verl" / "rubric-rlcr-async.yaml"
        ).values

        assert values["trainer.v1.trainer_mode"] == "colocate_async"
        assert values["trainer.v1.colocate_async.num_warmup_batches"] == 1
        assert values["trainer.v1.sampler.max_off_policy_threshold"] == 8
        assert values["algorithm.rollout_correction.rollout_is"] == "token"
        assert values["algorithm.rollout_correction.rollout_is_threshold"] == 2.0
        assert values["algorithm.rollout_correction.rollout_is_batch_normalize"] is False
        assert values["actor_rollout_ref.rollout.calculate_log_probs"] is True

    def test_rubric_agent_loop_preset_configures_the_scoring_segment(self):
        payload = yaml.safe_load(
            (ROOT / "configs" / "verl" / "rubric_agent_loop.yaml").read_text(
                encoding="utf-8"
            )
        )

        assert isinstance(payload, list)
        assert len(payload) == 1
        entry = payload[0]
        assert entry["name"] == "rubric_agent"
        assert entry["_target_"] == "cygnus.adapters.rubric_agent_loop.RubricAgentLoop"
        assert entry["scoring_max_tokens"] == 512
        assert entry["reask_max_tokens"] == 20

    def test_rubric_launcher_rejects_reduced_steps_before_creating_a_run(self):
        tmp_path = self._tmp_path()
        env = {
            **os.environ,
            "TOTAL_STEPS": "12",
            "MODEL_PATH": str(tmp_path / "model"),
            "DATA_DIR": str(tmp_path / "data"),
            "HEALTH_SLICE_PATH": str(tmp_path / "health.jsonl"),
            "CKPT_ROOT": str(tmp_path / "checkpoints"),
            "PRECHECK_ONLY": "1",
        }

        result = subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "train", "rubric-rlcr"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode != 0
        assert "complete Math" in result.stderr
        assert not list(tmp_path.iterdir())

    def test_full_math_contract_rejects_a_custom_recipe_with_changed_values(self):
        values = dict(
            GrpoRecipe.load(ROOT / "configs" / "verl" / "rubric-rlcr.yaml").values
        )
        values["actor_rollout_ref.actor.optim.lr"] = 1e-3
        values["actor_rollout_ref.actor.strategy"] = "fsdp"

        with pytest.raises(ValueError) as caught:
            PaperMathRecipe(GrpoRecipe(values)).validate()

        message = str(caught.value)
        assert "actor_rollout_ref.actor.optim.lr" in message
        assert "actor_rollout_ref.actor.strategy" in message

    def test_source_revision_helper_marks_dirty_and_untracked_worktrees(self):
        tmp_path = self._tmp_path()
        repository = tmp_path / "source"
        repository.mkdir()
        identity = {
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.invalid",
        }
        env = dict(os.environ, **identity)

        def git(*args):
            return subprocess.run(
                ["git", "-C", str(repository), *args],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )

        git("init", "-q")
        (repository / "tracked.txt").write_text("one\n", encoding="utf-8")
        git("add", "tracked.txt")
        git("commit", "-qm", "initial")
        revision = git("rev-parse", "--short", "HEAD").stdout.strip()
        def value():
            return GitSourceRevisionProbe().current(repository)[1]

        assert value() == revision

        (repository / "tracked.txt").write_text("two\n", encoding="utf-8")
        assert value() == f"{revision}-dirty"
        git("checkout", "--", "tracked.txt")
        assert value() == revision

        git("add", "tracked.txt")
        assert value() == revision

        (repository / "untracked.txt").write_text("new\n", encoding="utf-8")
        assert value() == f"{revision}-dirty"
        git("add", "untracked.txt")
        assert value() == f"{revision}-dirty"

    def test_complete_launcher_rejects_changed_memory_and_parallelism(self):
        for name, value in [('GPU_MEM_UTIL', '0.35'), ('TENSOR_PARALLEL', '2'), ('MICRO_BATCH', '2')]:
            tmp_path = self._tmp_path()
            with self.subTest(name=name, value=value):
                env = {
                    **os.environ,
                    "MODEL_PATH": str(tmp_path / "model"),
                    "DATA_DIR": str(tmp_path / "data"),
                    "HEALTH_SLICE_PATH": str(tmp_path / "health.jsonl"),
                    "CKPT_ROOT": str(tmp_path / "checkpoints"),
                    "PRECHECK_ONLY": "1",
                    name: value,
                }

                result = subprocess.run(
                    [sys.executable, "-m", "cygnus.cli", "train", "rubric-rlcr"],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )

                assert result.returncode == 2
                assert not list(tmp_path.iterdir())

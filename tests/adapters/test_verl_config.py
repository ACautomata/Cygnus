import os
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

from cygnus.adapters.verl_config import (
    GrpoRecipe,
    PaperMathRecipe,
    SegmentExpandedBatchValidation,
)

ROOT = Path(__file__).resolve().parents[2]


def test_recipe_matches_the_paper_grpo_math_config():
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


def test_st_validation_uses_expanded_prompt_rows_only_for_the_explicit_arm():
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


def test_st_validation_rejects_ambiguous_expansion_modes():
    policy = SegmentExpandedBatchValidation()

    with pytest.raises(ValueError, match="two segment rows"):
        policy.prompt_rows(
            train_batch_size=1,
            scoring_arm="",
            segment_loss_mode="joint_token_mean",
        )


def test_recipe_renders_hydra_override_arguments():
    recipe = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")

    overrides = recipe.overrides()

    assert "data.train_batch_size=64" in overrides
    assert "actor_rollout_ref.actor.optim.lr=5e-06" in overrides
    assert "actor_rollout_ref.actor.optim.lr_scheduler_type=linear" in overrides
    assert "actor_rollout_ref.actor.use_kl_loss=false" in overrides
    assert "+actor_rollout_ref.rollout.enable_sleep_mode=false" in overrides


def test_recipe_validation_names_the_missing_key(tmp_path):
    path = tmp_path / "grpo.yaml"
    path.write_text("data.train_batch_size: 64\n", encoding="utf-8")

    try:
        GrpoRecipe.load(path).validate()
    except ValueError as error:
        assert "actor_rollout_ref.rollout.n" in str(error)
    else:
        raise AssertionError("incomplete recipe was accepted")


def test_recipe_yaml_is_valid_yaml_mapping(tmp_path):
    payload = yaml.safe_load(
        (ROOT / "configs" / "verl" / "grpo.yaml").read_text(encoding="utf-8")
    )

    assert isinstance(payload, dict)
    assert payload["actor_rollout_ref.actor.strategy"] == "fsdp2"


def test_rubric_rlcr_preset_keeps_the_grpo_training_recipe():
    grpo = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")
    rubric_rlcr = GrpoRecipe.load(ROOT / "configs" / "verl" / "rubric-rlcr.yaml")

    rubric_rlcr.validate()
    assert rubric_rlcr.values == grpo.values


def test_rlcr_preset_keeps_the_grpo_training_recipe():
    grpo = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")
    rlcr = GrpoRecipe.load(ROOT / "configs" / "verl" / "rlcr.yaml")

    rlcr.validate()
    assert rlcr.values == grpo.values


def test_rubric_rlcr_async_preset_keeps_the_shared_training_recipe():
    grpo = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")
    asynchronous = GrpoRecipe.load(ROOT / "configs" / "verl" / "rubric-rlcr-async.yaml")

    asynchronous.validate()
    assert {key: asynchronous.values[key] for key in grpo.values} == grpo.values


def test_rubric_rlcr_async_preset_switches_on_colocate_async_and_token_tis():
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


def test_async_launcher_uses_the_custom_sampler_and_a_checkpoint_root():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_async_cygnus.sh").read_text(
        encoding="utf-8"
    )

    assert (
        "RECIPE_PATH=${RECIPE_PATH:-${REPO_ROOT}/configs/verl/"
        "rubric-rlcr-async.yaml}" in text
    )
    assert (
        "trainer.v1.sampler.custom_sampler.path="
        '"${REPO_ROOT}/cygnus/adapters/deferred_sampling.py"' in text
    )
    assert (
        "trainer.v1.sampler.custom_sampler.name="
        "CygnusDeferredScoringReplayBuffer" in text
    )
    assert "CKPT_ROOT=${CKPT_ROOT:-${PROJECT_ROOT}/checkpoints}" in text
    assert 'CKPT_DIR="${CKPT_ROOT}/${RUN_NAME}"' in text
    assert "CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-none}" in text
    assert "HEALTH_ENABLED=${HEALTH_ENABLED:-0}" in text
    assert "CYGNUS_DEFERRED_SCORING=" in text
    assert "default_agent_loop" not in text
    assert "agent_loop_config_path" not in text


def test_rubric_agent_loop_preset_configures_the_scoring_segment():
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


def test_rubric_launcher_has_no_smoke_mode():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )

    assert "EXPERIMENT_MODE=smoke" not in text
    assert "EXPERIMENT_MODE=${EXPERIMENT_MODE:-full}" in text
    assert "PRECHECK_ONLY=${PRECHECK_ONLY:-0}" in text


def test_rubric_launcher_propagates_the_verified_dcu_package_directory():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )

    assert "CYGNUS_PYTHON_PACKAGES" in text
    assert 'export PYTHONPATH="${CYGNUS_PYTHON_PACKAGES}:${REPO_ROOT}' in text
    assert 'ray_init.runtime_env.env_vars.PYTHONPATH="${PYTHONPATH}"' in text
    assert "TRITON_HIP_CLANG_PATH=/opt/dtk/aillvm/bin/clang" in text
    assert 'export VLLM_PLUGINS=""' in text
    assert "ray_init.runtime_env.env_vars.VLLM_PLUGINS=" in text


def test_rubric_launcher_uses_the_verified_colocated_memory_budget():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )

    assert "GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.30}" in text
    assert "OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-false}" in text
    assert "FSDP_OFFLOAD_POLICY=${FSDP_OFFLOAD_POLICY:-true}" in text
    assert "CPUOffloadPolicy" in text
    assert (
        'if [[ "${OPTIMIZER_OFFLOAD}" != "false" || "${FSDP_OFFLOAD_POLICY}" != "true" ]]; then'
        in text
    )
    assert "FSDP2 CPUOffloadPolicy" in text


def test_rubric_launcher_rejects_reduced_steps_before_creating_a_run(tmp_path):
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
        ["bash", str(ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "complete Math" in result.stderr
    assert not list(tmp_path.iterdir())


def test_rubric_launcher_defaults_to_the_complete_math_recipe():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )

    assert "EXPERIMENT_MODE=${EXPERIMENT_MODE:-full}" in text
    assert "TOTAL_STEPS=${TOTAL_STEPS:-234}" in text
    assert "TRAIN_BATCH=${TRAIN_BATCH:-64}" in text
    assert "ROLLOUT_N=${ROLLOUT_N:-32}" in text
    assert "MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-1024}" in text
    assert "MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-4096}" in text
    assert "HEALTH_INTERVAL=${HEALTH_INTERVAL:-10}" in text
    assert "HEALTH_SLICE_SIZE=${HEALTH_SLICE_SIZE:-500}" in text
    assert "HEALTH_SCORING_MAX_TOKENS=${HEALTH_SCORING_MAX_TOKENS:-512}" in text
    assert "TOTAL_STEPS=${TOTAL_STEPS:-12}" not in text
    assert "TRAIN_BATCH=${TRAIN_BATCH:-2}" not in text
    assert "MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-768}" not in text


def test_rubric_launcher_rejects_smoke_overrides_in_full_mode():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )

    assert 'if [[ "${EXPERIMENT_MODE}" == "full" ]]; then' in text
    assert "TOTAL_STEPS != 234" in text
    assert "TRAIN_BATCH != 64" in text
    assert "ROLLOUT_N != 32" in text
    assert "MINI_BATCH != 64" in text
    assert "MAX_RESPONSE_LEN != 4096" in text
    assert "HEALTH_INTERVAL != 10" in text
    assert "HEALTH_SLICE_SIZE != 500" in text
    assert "HEALTH_SCORING_MAX_TOKENS != 512" in text
    assert "MAX_MODEL_LEN < 10240" in text
    assert "HEALTH_SOLVE_MAX_TOKENS != 4096" in text
    assert "HEALTH_ROLLOUTS_PER_QUESTION != 4" in text
    assert 'CONFIDENCE_SOURCE}" != "scoring_segment"' in text
    assert 'REWARD_NUM_WORKERS}" != "1"' in text
    assert 'DEFAULT_AGENT_LOOP}" != "rubric_agent"' in text
    assert (
        'AGENT_LOOP_CONFIG}" != "${REPO_ROOT}/configs/verl/rubric_agent_loop.yaml"'
        in text
    )
    assert 'HEALTH_REASK_MAX_TOKENS}" != "20"' in text
    assert 'HEALTH_TEMPERATURE}" != "0.7"' in text
    assert 'OVERLONG_BUFFER_LEN}" != ""' in text
    assert "complete Math settings cannot be" in text


def test_rubric_launcher_requires_external_volumes_for_every_artifact():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )

    assert (
        'MODEL_PATH=${MODEL_PATH:?"set MODEL_PATH to the external model mount"}' in text
    )
    assert 'DATA_DIR=${DATA_DIR:?"set DATA_DIR to the external dataset mount"}' in text
    assert (
        'CKPT_ROOT=${CKPT_ROOT:?"set CKPT_ROOT to the external rw checkpoint mount"}'
        in text
    )
    assert (
        'HEALTH_SLICE_PATH=${HEALTH_SLICE_PATH:?"set HEALTH_SLICE_PATH to the external dataset mount"}'
        in text
    )
    assert 'CYGNUS_CKPT_ROOT="${CKPT_ROOT}/cygnus"' in text
    assert 'RUN_ROOT="${CYGNUS_CKPT_ROOT}/${RUN_NAME}/runs"' in text
    assert 'RUN_DIR="${RUN_ROOT}"' in text
    assert 'CKPT_DIR="${CYGNUS_CKPT_ROOT}/${RUN_NAME}/checkpoints"' in text
    assert 'HEALTH_OUTPUT_DIR="${RUN_DIR}"' in text
    assert "HEALTH_OUTPUT_DIR=${HEALTH_OUTPUT_DIR:-${RUN_DIR}}" not in text


def test_rubric_launcher_rejects_unsafe_or_nonpersistent_paths():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )

    assert "/root|/root/*|/tmp|/tmp/*" in text
    assert 'findmnt -T "${MOUNT_PATH}"' in text
    assert '"${MOUNT_TARGET}" == "/"' in text
    assert '"${MOUNT_FSTYPE}" == "overlay"' in text
    assert '[[ ! -d "${CKPT_ROOT}" || ! -w "${CKPT_ROOT}" ]]' in text
    assert '[[ ! -r "${MODEL_PATH}" ]]' in text
    assert '! -r "${DATA_DIR}/train.parquet"' in text
    assert '[[ ! -r "${HEALTH_SLICE_PATH}" ]]' in text


def test_rubric_launcher_retains_every_checkpoint_of_the_complete_run():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )

    assert "trainer.max_actor_ckpt_to_keep=1000" in text
    assert "trainer.max_actor_ckpt_to_keep=2" not in text
    assert "RESUME_MODE=${RESUME_MODE:-auto}" in text
    assert 'trainer.resume_mode="${RESUME_MODE}"' in text
    assert "trainer.del_local_ckpt_after_load=False" in text



def test_frozen_st_pilot_resolves_its_source_before_run_directory():
    launcher = Path(
        os.environ.get(
            "CYGNUS_TEST_LAUNCHER",
            ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh",
        )
    )
    text = launcher.read_text()
    guard = 'if [[ "${SCRIPT_PATH}" == */runs/launch.sh'
    provenance = text.index("SCORING_PROVENANCE=$(env")
    assert text.index(guard) < provenance
    assert 'if [[ -n "${REPO_ROOT:-}" ]]; then' in text
    assert 'elif [[ "${SCRIPT_PATH%/*}" == */scripts ]]; then' in text


def test_rubric_launcher_freezes_the_run_mode_and_external_output_paths():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )

    for entry in (
        "EXPERIMENT_MODE=${EXPERIMENT_MODE}",
        "RUN_ROOT=${RUN_ROOT}",
        "RUN_DIR=${RUN_DIR}",
        "CKPT_ROOT=${CKPT_ROOT}",
        "CKPT_DIR=${CKPT_DIR}",
        "DIAG_DIR=${DIAG_DIR}",
    ):
        assert entry in text
    assert "trainer.project_name=cygnus-rubric-rlcr" in text


def test_rubric_launcher_applies_the_audited_lr_and_truncation_patches():
    launcher = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )
    patch_script = (ROOT / "scripts" / "apply_dcu_patches.sh").read_text(
        encoding="utf-8"
    )

    assert 'bash "${REPO_ROOT}/scripts/apply_dcu_patches.sh"' in launcher
    assert "0004-linear-lr-scheduler.patch" in patch_script
    assert "0005-truncated-rollout-mask.patch" in patch_script


def test_full_math_contract_rejects_a_custom_recipe_with_changed_values():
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


def test_rubric_launcher_requires_the_full_math_contract_in_full_mode():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )

    code = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    assert "REQUIRE_FULL_MATH=1" in code
    assert 'VERL_DAS_ROOT="${VERL_DAS_ROOT}" CHECK_ONLY=1 bash' in code
    assert 'bash "${REPO_ROOT}/scripts/apply_dcu_patches.sh"' in code
    assert code.index("CHECK_ONLY=1 bash") < code.index(
        'if [[ "${PRECHECK_ONLY}" == "1" ]]'
    )
    assert code.index('if [[ "${PRECHECK_ONLY}" == "1" ]]') < code.index("mkdir -p")
    assert "--require-full-math" in code
    assert "export CYGNUS_HEALTH_ATTEMPT_ID=" in code
    assert "env_vars.CYGNUS_HEALTH_ATTEMPT_ID=" in code
    assert 'rm -f "${RUN_DIR}/exit_code"' in code
    assert "export CYGNUS_SOURCE_REVISION\n" in code
    assert 'export CYGNUS_SOURCE_REVISION="${RUN_SHA}"' not in code
    assert 'source "${REPO_ROOT}/scripts/source_revision.sh"' in code
    assert 'CYGNUS_SOURCE_REVISION=$(source_revision "${REPO_ROOT}")' in code
    assert "MICRO_BATCH" in text
    assert 'if [[ ! -f "${RUN_DIR}/launch_env.txt" ]]' in code
    assert 'if [[ ! -f "${RECIPE_OVERRIDES}" ]]' in code


def test_rubric_launcher_generates_the_acceptance_report_in_the_run_dir():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )

    assert 'scripts/report_rubric_rlcr_run.py" "${RUN_DIR}"' in text
    assert "trap finish_run EXIT" in text
    assert 'exit "${status}"' in text
    assert 'PYTHONPATH="${REPO_ROOT}" /usr/bin/python3' in text


def test_rubric_launcher_wires_the_agent_loop_and_buffered_reward():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
        encoding="utf-8"
    )

    assert (
        "actor_rollout_ref.rollout.agent.default_agent_loop="
        '"${DEFAULT_AGENT_LOOP}"' in text
    )
    assert (
        "actor_rollout_ref.rollout.agent.agent_loop_config_path="
        '"${AGENT_LOOP_CONFIG}"' in text
    )
    assert 'reward.num_workers="${REWARD_NUM_WORKERS}"' in text
    assert 'CYGNUS_ROLLOUT_N=\\"${ROLLOUT_N}\\"' in text
    assert 'CYGNUS_GROUP_TIMEOUT_S=\\"${GROUP_TIMEOUT_S}\\"' in text


def test_rlcr_launcher_uses_the_tabc_data_and_the_rollout_tag_source():
    text = (ROOT / "scripts" / "launch_rlcr_cygnus.sh").read_text(encoding="utf-8")

    assert "CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-rollout_tag}" in text
    assert "DATA_DIR=${DATA_DIR:-${PROJECT_ROOT}/data/big-math-digits-tabc}" in text
    assert "RECIPE_PATH=${RECIPE_PATH:-${REPO_ROOT}/configs/verl/rlcr.yaml}" in text
    assert 'CYGNUS_CONFIDENCE_SOURCE="${CONFIDENCE_SOURCE}"' in text
    assert "default_agent_loop" not in text
    assert "agent_loop_config_path" not in text
    assert "REWARD_NUM_WORKERS" not in text


def test_three_launchers_share_one_reward_manager_and_differ_only_in_source():
    launchers = {
        "grpo": (ROOT / "scripts" / "launch_grpo_cygnus.sh").read_text(
            encoding="utf-8"
        ),
        "rlcr": (ROOT / "scripts" / "launch_rlcr_cygnus.sh").read_text(
            encoding="utf-8"
        ),
        "rubric-rlcr": (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text(
            encoding="utf-8"
        ),
    }
    expected_defaults = {
        "grpo": "CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-none}",
        "rlcr": "CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-rollout_tag}",
        "rubric-rlcr": ("CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-scoring_segment}"),
    }

    for name, text in launchers.items():
        assert "reward.reward_manager.source=importlib" in text
        assert "reward.reward_manager.name=VerlRewardManager" in text
        assert (
            "reward.reward_manager.module.path="
            '"${REPO_ROOT}/cygnus/adapters/verl_reward.py"' in text
        )
        assert expected_defaults[name] in text
        assert 'CYGNUS_CONFIDENCE_SOURCE="${CONFIDENCE_SOURCE}"' in text


def test_launchers_pin_the_repo_root_into_the_frozen_copy():
    for name in (
        "launch_grpo_dcu.sh",
        "launch_grpo_cygnus.sh",
        "launch_rlcr_cygnus.sh",
        "launch_rubric_rlcr_cygnus.sh",
        "launch_rubric_rlcr_async_cygnus.sh",
    ):
        text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert (
            'sed -i "s|^REPO_ROOT=.*|REPO_ROOT=\\"${REPO_ROOT}\\"|" '
            '"${RUN_DIR}/launch.sh"' in text
        )


def test_rubric_launchers_budget_two_solve_segments_for_the_scoring_turn():
    for name in (
        "launch_rubric_rlcr_cygnus.sh",
        "launch_rubric_rlcr_async_cygnus.sh",
    ):
        text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert (
            "MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MAX_PROMPT_LEN + 2 * "
            "MAX_RESPONSE_LEN + 1024))}" in text
        )


def test_source_revision_helper_marks_dirty_and_untracked_worktrees(tmp_path):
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
    helper = ROOT / "scripts" / "source_revision.sh"
    command = (
        f"source {shlex.quote(str(helper))}; "
        f"source_revision {shlex.quote(str(repository))}"
    )

    def value():
        return subprocess.run(
            ["bash", "-c", command],
            check=True,
            capture_output=True,
            text=True,
        ).stdout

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


def test_dcu_launcher_writes_the_exit_code_artifact():
    text = (ROOT / "scripts" / "launch_grpo_dcu.sh").read_text(encoding="utf-8")

    assert 'trap \'status=$?; echo "${status}" > "${RUN_DIR}/exit_code"\' EXIT' in text


def test_eval_replica_launcher_parameterizes_the_context_length():
    text = (ROOT / "scripts" / "serve_eval_replicas.sh").read_text(encoding="utf-8")

    assert "MAX_MODEL_LEN=${MAX_MODEL_LEN:-12288}" in text
    assert '--max-model-len "${MAX_MODEL_LEN}"' in text


def test_rubric_launcher_prechecks_the_shared_import_environment_before_creating_a_run():
    text = (ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh").read_text()
    precheck = text[:text.index('if [[ "${PRECHECK_ONLY}" == "1" ]]')]
    assert 'if [[ ! -d "${CYGNUS_PYTHON_PACKAGES}" ]]' in precheck
    assert 'export VLLM_PLUGINS=""' in precheck
    assert 'export PYTHONPATH="${CYGNUS_PYTHON_PACKAGES}:${REPO_ROOT}' in precheck
    assert 'import cygnus.adapters.verl_reward' in precheck
    assert 'vllm.platform_plugins' in precheck
    assert 'vllm.general_plugins' in precheck
    assert 'from vllm.platforms import current_platform' in precheck


@pytest.mark.parametrize(
    "name,value",
    [("GPU_MEM_UTIL", "0.35"), ("TENSOR_PARALLEL", "2"), ("MICRO_BATCH", "2")],
)
def test_complete_launcher_rejects_changed_memory_and_parallelism(
    tmp_path, name, value
):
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
        ["bash", str(ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert not list(tmp_path.iterdir())

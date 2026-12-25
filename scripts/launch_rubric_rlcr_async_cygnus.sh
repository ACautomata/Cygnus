#!/usr/bin/env bash
# rubric-rlcr async (colocate_async + token-level TIS) on 8 DCU cards.
#
# Mirrors scripts/launch_rubric_rlcr_cygnus.sh with these differences:
#   1. configs/verl/rubric-rlcr-async.yaml: colocate_async, token-level
#      truncated IS with threshold 2.0, rollout logprobs on
#   2. no custom AgentLoop: the solve segment is verl's single-turn loop
#   3. confidence source "none" at rollout time; the placeholder reward is
#      overwritten by the deferred scoring pass
#   4. the custom replay buffer cygnus.adapters.deferred_scoring scores the
#      sampled batch after the previous step's weight sync and before the
#      trainer pauses the rollout engine
#   5. scorer health checks are off (they would add generation while the
#      deferred pass is measuring the async steady state)
#   6. CKPT_ROOT moves the checkpoint tree outside the shared workspace
#
# The defaults below are a smoke run (2 prompts x 32 rollouts). For the full
# paper recipe pass TRAIN_BATCH=64 ROLLOUT_N=32 MINI_BATCH=64 TOTAL_STEPS=234.
#
# Overridable environment variables:
#   RUN_NAME, RUN_SHA, PROJECT_ROOT, VERL_DAS_ROOT, MODEL_PATH, DATA_DIR,
#   RECIPE_PATH, CKPT_ROOT, TOTAL_STEPS, SAVE_FREQ, TRAIN_BATCH, ROLLOUT_N,
#   MINI_BATCH, MICRO_BATCH, MAX_PROMPT_LEN, MAX_RESPONSE_LEN, MAX_MODEL_LEN,
#   GPU_MEM_UTIL, TENSOR_PARALLEL, OPTIMIZER_OFFLOAD, FSDP_OFFLOAD_POLICY,
#   REWARD_NUM_WORKERS, CONFIDENCE_SOURCE, DEFERRED_SCORING,
#   SCORING_MAX_TOKENS, SCORING_REASK_MAX_TOKENS, SCORING_CONCURRENCY,
#   SCORING_ARM (must be empty: rubric-rlcr-st is synchronous only)
set -eo pipefail

SCRIPT_PATH=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}
VERL_DAS_ROOT=${VERL_DAS_ROOT:-${PROJECT_ROOT}/src/third_party/verl-das}
MODEL_PATH=${MODEL_PATH:-${PROJECT_ROOT}/data/models/Qwen2.5-7B}
DATA_DIR=${DATA_DIR:-${PROJECT_ROOT}/data/big-math-digits}
RECIPE_PATH=${RECIPE_PATH:-${REPO_ROOT}/configs/verl/rubric-rlcr-async.yaml}
RUN_SHA=${RUN_SHA:-$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo nogit)}
RUN_NAME=${RUN_NAME:-$(date +%Y%m%d-%H%M%S)-${RUN_SHA}}
TOTAL_STEPS=${TOTAL_STEPS:-12}
SAVE_FREQ=${SAVE_FREQ:-12}
TRAIN_BATCH=${TRAIN_BATCH:-2}
ROLLOUT_N=${ROLLOUT_N:-32}
MINI_BATCH=${MINI_BATCH:-${TRAIN_BATCH}}
MICRO_BATCH=${MICRO_BATCH:-1}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-1024}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-768}
# The scoring request carries the solve segment twice — the assistant turn
# plus the verbatim quote in the rubric turn — followed by the rubric text
# and a 512-token scoring completion, so the default budgets two response
# copies even though the solve and scoring segments are separate requests
# in the async flow.
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MAX_PROMPT_LEN + 2 * MAX_RESPONSE_LEN + 1024))}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.35}
TENSOR_PARALLEL=${TENSOR_PARALLEL:-1}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-false}
FSDP_OFFLOAD_POLICY=${FSDP_OFFLOAD_POLICY:-true}
CKPT_ROOT=${CKPT_ROOT:-${PROJECT_ROOT}/checkpoints}
CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-none}
REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-8}
DEFERRED_SCORING=${DEFERRED_SCORING:-1}
SCORING_MAX_TOKENS=${SCORING_MAX_TOKENS:-512}
SCORING_REASK_MAX_TOKENS=${SCORING_REASK_MAX_TOKENS:-20}
SCORING_CONCURRENCY=${SCORING_CONCURRENCY:-64}
HEALTH_ENABLED=${HEALTH_ENABLED:-0}
SCORING_ARM=${SCORING_ARM:-}

PLAN_ONLY=${PLAN_ONLY:-0}

export_reward_shape() {
    # Pin the reward shape: these baselines use the paper reward, and an ambient
    # CYGNUS_REWARD_SHAPE / CYGNUS_REWARD_TAU (for example left over from a bimodal
    # arm launch) must not silently change their reward.
    export CYGNUS_REWARD_SHAPE=paper
    unset CYGNUS_REWARD_TAU
}

# rubric-rlcr-st needs both segments' old logprobs from the same training-step
# behavior policy; the asynchronous deferred-scoring timing cannot provide it.
if [[ -n "${SCORING_ARM}" ]]; then
    echo "ERROR: rubric-rlcr-st requires synchronous scoring training; asynchronous deferred scoring is not supported (SCORING_ARM=${SCORING_ARM})" >&2
    exit 2
fi

SEQUENCES_PER_STEP=$((TRAIN_BATCH * ROLLOUT_N))
if (( SEQUENCES_PER_STEP < 8 || SEQUENCES_PER_STEP % 8 != 0 )); then
    echo "ERROR: TRAIN_BATCH * ROLLOUT_N = ${SEQUENCES_PER_STEP}; verl requires a positive multiple of the 8 GPUs" >&2
    exit 1
fi

if [[ "${PLAN_ONLY}" == "1" ]]; then
    export_reward_shape
    echo "PLAN reward_shape=${CYGNUS_REWARD_SHAPE}"
    echo "PLAN reward_tau=${CYGNUS_REWARD_TAU-}"
    exit 0
fi

RUN_DIR="${PROJECT_ROOT}/runs/${RUN_NAME}"
CKPT_DIR="${CKPT_ROOT}/${RUN_NAME}"
DIAG_DIR="${RUN_DIR}/reward_diagnostics"
PLACEHOLDER_DIAG_DIR="${RUN_DIR}/reward_diagnostics_rollout"
EVIDENCE_DIR="${RUN_DIR}/deferred_scoring"
bash "${REPO_ROOT}/scripts/check_experiment_release.sh"
mkdir -p "${RUN_DIR}" "${CKPT_DIR}" "${DIAG_DIR}" "${PLACEHOLDER_DIAG_DIR}" "${EVIDENCE_DIR}"
trap 'status=$?; echo "${status}" > "${RUN_DIR}/exit_code"' EXIT

# Freeze the run name and repo root into the per-run copy once.
if [[ "${SCRIPT_PATH}" != "${RUN_DIR}/launch.sh" && ! -f "${RUN_DIR}/launch.sh" ]]; then
    cp "${SCRIPT_PATH}" "${RUN_DIR}/launch.sh"
    sed -i "s|^RUN_NAME=.*|RUN_NAME=\"${RUN_NAME}\"|" "${RUN_DIR}/launch.sh"
    sed -i "s|^REPO_ROOT=.*|REPO_ROOT=\"${REPO_ROOT}\"|" "${RUN_DIR}/launch.sh"
    chmod +x "${RUN_DIR}/launch.sh"
fi

# Record the effective environment so the run can be replayed exactly.
cat > "${RUN_DIR}/launch_env.txt" <<EOF
RUN_NAME=${RUN_NAME}
RUN_SHA=${RUN_SHA}
PROJECT_ROOT=${PROJECT_ROOT}
VERL_DAS_ROOT=${VERL_DAS_ROOT}
MODEL_PATH=${MODEL_PATH}
DATA_DIR=${DATA_DIR}
RECIPE_PATH=${RECIPE_PATH}
CKPT_ROOT=${CKPT_ROOT}
CKPT_DIR=${CKPT_DIR}
TOTAL_STEPS=${TOTAL_STEPS}
SAVE_FREQ=${SAVE_FREQ}
TRAIN_BATCH=${TRAIN_BATCH}
ROLLOUT_N=${ROLLOUT_N}
MINI_BATCH=${MINI_BATCH}
MICRO_BATCH=${MICRO_BATCH}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN}
MAX_MODEL_LEN=${MAX_MODEL_LEN}
GPU_MEM_UTIL=${GPU_MEM_UTIL}
TENSOR_PARALLEL=${TENSOR_PARALLEL}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD}
FSDP_OFFLOAD_POLICY=${FSDP_OFFLOAD_POLICY}
CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE}
REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS}
DEFERRED_SCORING=${DEFERRED_SCORING}
SCORING_MAX_TOKENS=${SCORING_MAX_TOKENS}
SCORING_REASK_MAX_TOKENS=${SCORING_REASK_MAX_TOKENS}
SCORING_CONCURRENCY=${SCORING_CONCURRENCY}
HEALTH_ENABLED=${HEALTH_ENABLED}
EOF

# Tee everything to the run log while keeping the exit code.
if [[ "${RUBRIC_LOG_TEE:-1}" == "1" ]]; then
    export RUBRIC_LOG_TEE=0
    exec > >(tee -a "${RUN_DIR}/train.log") 2>&1
fi

source /opt/dtk/env.sh
export VERL_USE_EXTERNAL_MODULES=cygnus.verlplugin
export PYTHONPATH="${REPO_ROOT}:${VERL_DAS_ROOT}:${VERL_DAS_ROOT}/third_party/verl${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export VLLM_CUDART_SO_PATH=/opt/dtk/hip/lib/libgalaxyhip.so
export TRITON_HIP_CLANG_PATH=/opt/dtk/aillvm/bin/clang
export TRITON_HIP_LLD_PATH=/opt/dtk/aillvm/bin/ld.lld
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export OMP_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=true
export TRANSFORMERS_VERBOSITY=error
export CYGNUS_CONFIDENCE_SOURCE="${CONFIDENCE_SOURCE}"
export_reward_shape
export CYGNUS_ROLLOUT_N="${ROLLOUT_N}"
export CYGNUS_REWARD_DIAGNOSTICS_DIR="${PLACEHOLDER_DIAG_DIR}"
export CYGNUS_DEFERRED_SCORING="${DEFERRED_SCORING}"
export CYGNUS_DEFERRED_SCORING_DIR="${EVIDENCE_DIR}"
export CYGNUS_DEFERRED_DIAGNOSTICS_DIR="${DIAG_DIR}"
export CYGNUS_SCORING_MAX_TOKENS="${SCORING_MAX_TOKENS}"
export CYGNUS_SCORING_REASK_MAX_TOKENS="${SCORING_REASK_MAX_TOKENS}"
export CYGNUS_SCORING_CONCURRENCY="${SCORING_CONCURRENCY}"
export CYGNUS_RUN_NAME="${RUN_NAME}"
export CYGNUS_SOURCE_REVISION="${RUN_SHA}"
export CYGNUS_HEALTH_ENABLED="${HEALTH_ENABLED}"
export VERL_FILE_LOGGER_PATH="${RUN_DIR}/metrics.jsonl"
export TENSORBOARD_DIR="${RUN_DIR}/tensorboard"
# Do not export HIP_VISIBLE_DEVICES: Ray assigns one card per actor.

{
    echo "run_name=${RUN_NAME}"
    echo "run_sha=${RUN_SHA}"
    echo "date=$(date -Is)"
    echo "model_path=${MODEL_PATH}"
    echo "data_dir=${DATA_DIR}"
    echo "recipe=${RECIPE_PATH}"
    echo "ckpt_root=${CKPT_ROOT} ckpt_dir=${CKPT_DIR}"
    echo "confidence_source=${CONFIDENCE_SOURCE} reward_num_workers=${REWARD_NUM_WORKERS}"
    echo "deferred_scoring=${DEFERRED_SCORING} evidence_dir=${EVIDENCE_DIR} diagnostics_dir=${DIAG_DIR} placeholder_diagnostics_dir=${PLACEHOLDER_DIAG_DIR}"
    echo "scoring_max_tokens=${SCORING_MAX_TOKENS} reask_max_tokens=${SCORING_REASK_MAX_TOKENS} concurrency=${SCORING_CONCURRENCY}"
    echo "train_batch=${TRAIN_BATCH} rollout_n=${ROLLOUT_N} mini_batch=${MINI_BATCH} micro_batch=${MICRO_BATCH} sequences_per_step=${SEQUENCES_PER_STEP}"
    echo "max_prompt_len=${MAX_PROMPT_LEN} max_response_len=${MAX_RESPONSE_LEN} max_model_len=${MAX_MODEL_LEN}"
    echo "total_steps=${TOTAL_STEPS} save_freq=${SAVE_FREQ}"
    echo "tensor_parallel=${TENSOR_PARALLEL} gpu_mem_util=${GPU_MEM_UTIL} optimizer_offload=${OPTIMIZER_OFFLOAD} fsdp_offload_policy=${FSDP_OFFLOAD_POLICY}"
    echo "pytorch_alloc_conf=${PYTORCH_ALLOC_CONF}"
    /usr/bin/python3 - <<'PY'
import importlib.metadata as md
import torch
print("torch", torch.__version__, "hip", torch.version.hip,
      "cuda_available", torch.cuda.is_available(),
      "device_count", torch.cuda.device_count())
for name in ("triton", "vllm", "vllm-hcu", "transformers", "ray", "numpy",
             "tensordict", "transferqueue", "math-verify", "flash-attn",
             "lightop", "deepgemm", "lmslim", "torchvision"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "ABSENT")
PY
    git -C "${VERL_DAS_ROOT}" log -1 --oneline
    git -C "${VERL_DAS_ROOT}/third_party/verl" log -1 --oneline
} > "${RUN_DIR}/env.txt" 2>&1 || true

# Render the recipe before touching Ray, so a bad recipe aborts early.
RECIPE_OVERRIDES="${RUN_DIR}/recipe_overrides.txt"
/usr/bin/python3 "${REPO_ROOT}/scripts/render_verl_recipe.py" "${RECIPE_PATH}" > "${RECIPE_OVERRIDES}"
mapfile -t RECIPE_ARGS < "${RECIPE_OVERRIDES}"

ray stop --force >/dev/null 2>&1 || true

echo "RUN ${RUN_NAME}"
echo "RUN_DIR ${RUN_DIR}"
echo "CKPT_DIR ${CKPT_DIR}"
echo "DIAG_DIR ${DIAG_DIR}"
echo "EVIDENCE_DIR ${EVIDENCE_DIR}"

/usr/bin/python3 -m verl.trainer.main_ppo \
    --config-path=config \
    --config-name=ppo_trainer \
    "${RECIPE_ARGS[@]}" \
    data.train_files="${DATA_DIR}/train.parquet" \
    data.val_files="${DATA_DIR}/test.parquet" \
    data.train_batch_size="${TRAIN_BATCH}" \
    data.max_prompt_length="${MAX_PROMPT_LEN}" \
    data.max_response_length="${MAX_RESPONSE_LEN}" \
    data.dataloader_num_workers=0 \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BATCH}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH}" \
    actor_rollout_ref.actor.use_dynamic_bsz=false \
    actor_rollout_ref.actor.fsdp_config.param_offload=false \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="${OPTIMIZER_OFFLOAD}" \
    actor_rollout_ref.actor.fsdp_config.offload_policy="${FSDP_OFFLOAD_POLICY}" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TENSOR_PARALLEL}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEM_UTIL}" \
    actor_rollout_ref.rollout.free_cache_engine=false \
    actor_rollout_ref.rollout.enforce_eager=True \
    trainer.v1.sampler.custom_sampler.path="${REPO_ROOT}/cygnus/adapters/deferred_sampling.py" \
    trainer.v1.sampler.custom_sampler.name=CygnusDeferredScoringReplayBuffer \
    reward.num_workers="${REWARD_NUM_WORKERS}" \
    reward.reward_manager.source=importlib \
    reward.reward_manager.name=VerlRewardManager \
    reward.reward_manager.module.path="${REPO_ROOT}/cygnus/adapters/verl_reward.py" \
    trainer.critic_warmup=0 \
    trainer.logger=[console,file] \
    trainer.project_name=cygnus-t12-rubric-rlcr-async \
    trainer.experiment_name="${RUN_NAME}" \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=8 \
    trainer.device=cuda \
    trainer.total_training_steps="${TOTAL_STEPS}" \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.resume_mode=disable \
    trainer.default_local_dir="${CKPT_DIR}" \
    +ray_kwargs.ray_init.num_gpus=8 \
    +ray_kwargs.ray_init.runtime_env.env_vars.TRITON_HIP_CLANG_PATH=/opt/dtk/aillvm/bin/clang \
    +ray_kwargs.ray_init.runtime_env.env_vars.TRITON_HIP_LLD_PATH=/opt/dtk/aillvm/bin/ld.lld \
    +ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CUDART_SO_PATH=/opt/dtk/hip/lib/libgalaxyhip.so \
    +ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES=cygnus.verlplugin \
    +ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="${PYTHONPATH}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_CONFIDENCE_SOURCE="${CONFIDENCE_SOURCE}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_ROLLOUT_N=\"${ROLLOUT_N}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_DIAGNOSTICS_DIR="${PLACEHOLDER_DIAG_DIR}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_DEFERRED_SCORING=\"${DEFERRED_SCORING}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_DEFERRED_SCORING_DIR="${EVIDENCE_DIR}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_DEFERRED_DIAGNOSTICS_DIR="${DIAG_DIR}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_SCORING_MAX_TOKENS=\"${SCORING_MAX_TOKENS}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_SCORING_REASK_MAX_TOKENS=\"${SCORING_REASK_MAX_TOKENS}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_SCORING_CONCURRENCY=\"${SCORING_CONCURRENCY}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_RUN_NAME=\"${RUN_NAME}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_SOURCE_REVISION=\"${RUN_SHA}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_ENABLED=\"${HEALTH_ENABLED}\" \
    hydra.run.dir="${RUN_DIR}/hydra"

/usr/bin/python3 "${REPO_ROOT}/scripts/summarize_reward_diagnostics.py" \
    "${DIAG_DIR}" "${RUN_DIR}/reward_summary.json"
/usr/bin/python3 "${REPO_ROOT}/scripts/summarize_scoring_costs.py" \
    "${RUN_DIR}/reward_summary.json" "${RUN_DIR}/metrics.jsonl" \
    "${RUN_DIR}/scoring_costs.json"
/usr/bin/python3 "${REPO_ROOT}/scripts/summarize_deferred_scoring.py" \
    "${EVIDENCE_DIR}" "${RUN_DIR}/deferred_scoring_summary.json"

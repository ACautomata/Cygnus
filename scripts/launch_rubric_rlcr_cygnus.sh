#!/usr/bin/env bash
# rubric-rlcr (paper recipe) on 8 DCU cards.
#
# Mirrors scripts/launch_grpo_cygnus.sh, with five rubric-rlcr specifics:
#   1. configs/verl/rubric-rlcr.yaml (same training recipe as grpo.yaml)
#   2. the rubric AgentLoop from configs/verl/rubric_agent_loop.yaml
#   3. confidence from the scoring segment
#   4. reward.num_workers=1 so one uid group reaches one buffering reward worker
#   5. the scorer health record on a fixed slice at step 0 and every 10 steps
#      (HEALTH_ENABLED=1 by default; it never changes the training batch)
#
# The defaults below are a smoke run (2 prompts x 32 rollouts). For the full
# paper recipe pass TRAIN_BATCH=64 ROLLOUT_N=32 MINI_BATCH=64 TOTAL_STEPS=234.
#
# Overridable environment variables:
#   RUN_NAME, RUN_SHA, PROJECT_ROOT, VERL_DAS_ROOT, MODEL_PATH, DATA_DIR,
#   RECIPE_PATH, AGENT_LOOP_CONFIG, DEFAULT_AGENT_LOOP, TOTAL_STEPS, SAVE_FREQ,
#   TRAIN_BATCH, ROLLOUT_N, MINI_BATCH, MICRO_BATCH, MAX_PROMPT_LEN,
#   MAX_RESPONSE_LEN, MAX_MODEL_LEN, GPU_MEM_UTIL, TENSOR_PARALLEL,
#   OPTIMIZER_OFFLOAD, FSDP_OFFLOAD_POLICY, REWARD_NUM_WORKERS,
#   GROUP_TIMEOUT_S, HEALTH_ENABLED, HEALTH_SLICE_PATH, HEALTH_INTERVAL,
#   HEALTH_SLICE_SIZE, HEALTH_ROLLOUTS_PER_QUESTION, HEALTH_CONCURRENCY,
#   HEALTH_SOLVE_MAX_TOKENS, HEALTH_OUTPUT_DIR, OVERLONG_BUFFER_LEN
set -eo pipefail

SCRIPT_PATH=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}
VERL_DAS_ROOT=${VERL_DAS_ROOT:-${PROJECT_ROOT}/src/third_party/verl-das}
MODEL_PATH=${MODEL_PATH:-${PROJECT_ROOT}/data/models/Qwen2.5-7B}
DATA_DIR=${DATA_DIR:-${PROJECT_ROOT}/data/big-math-digits}
RECIPE_PATH=${RECIPE_PATH:-${REPO_ROOT}/configs/verl/rubric-rlcr.yaml}
AGENT_LOOP_CONFIG=${AGENT_LOOP_CONFIG:-${REPO_ROOT}/configs/verl/rubric_agent_loop.yaml}
DEFAULT_AGENT_LOOP=${DEFAULT_AGENT_LOOP:-rubric_agent}
CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-scoring_segment}
REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}
GROUP_TIMEOUT_S=${GROUP_TIMEOUT_S:-600}
RUN_SHA=${RUN_SHA:-$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo nogit)}
RUN_NAME=${RUN_NAME:-$(date +%Y%m%d-%H%M%S)-${RUN_SHA}}
TOTAL_STEPS=${TOTAL_STEPS:-12}
SAVE_FREQ=${SAVE_FREQ:-10}
TRAIN_BATCH=${TRAIN_BATCH:-2}
ROLLOUT_N=${ROLLOUT_N:-32}
MINI_BATCH=${MINI_BATCH:-${TRAIN_BATCH}}
MICRO_BATCH=${MICRO_BATCH:-1}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-1024}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-768}
# The rubric scoring request carries the solve segment twice — the assistant
# turn plus the verbatim quote in the rubric turn — followed by the rubric
# text and a 512-token scoring completion, so the default budgets two
# response copies. The old single-copy budget made the rollout server reject
# the longest solutions, which then fell back to group imputation instead of
# being scored.
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MAX_PROMPT_LEN + 2 * MAX_RESPONSE_LEN + 1024))}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.40}
TENSOR_PARALLEL=${TENSOR_PARALLEL:-1}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-false}
FSDP_OFFLOAD_POLICY=${FSDP_OFFLOAD_POLICY:-true}
HEALTH_ENABLED=${HEALTH_ENABLED:-1}
HEALTH_SLICE_PATH=${HEALTH_SLICE_PATH:-${PROJECT_ROOT}/data/health-slice/health-slice-500.jsonl}
HEALTH_OUTPUT_DIR=${HEALTH_OUTPUT_DIR:-${PROJECT_ROOT}/runs/${RUN_NAME}}
HEALTH_INTERVAL=${HEALTH_INTERVAL:-10}
HEALTH_SLICE_SIZE=${HEALTH_SLICE_SIZE:-500}
HEALTH_ROLLOUTS_PER_QUESTION=${HEALTH_ROLLOUTS_PER_QUESTION:-4}
HEALTH_CONCURRENCY=${HEALTH_CONCURRENCY:-64}
HEALTH_SOLVE_MAX_TOKENS=${HEALTH_SOLVE_MAX_TOKENS:-${MAX_RESPONSE_LEN}}
HEALTH_SCORING_MAX_TOKENS=${HEALTH_SCORING_MAX_TOKENS:-512}
HEALTH_REASK_MAX_TOKENS=${HEALTH_REASK_MAX_TOKENS:-20}
HEALTH_SEED=${HEALTH_SEED:-43}
HEALTH_TEMPERATURE=${HEALTH_TEMPERATURE:-0.7}
CKPT_ROOT=${CKPT_ROOT:-${PROJECT_ROOT}/checkpoints}
OVERLONG_BUFFER_LEN=${OVERLONG_BUFFER_LEN:-}

SEQUENCES_PER_STEP=$((TRAIN_BATCH * ROLLOUT_N))
if (( SEQUENCES_PER_STEP < 8 || SEQUENCES_PER_STEP % 8 != 0 )); then
    echo "ERROR: TRAIN_BATCH * ROLLOUT_N = ${SEQUENCES_PER_STEP}; verl requires a positive multiple of the 8 GPUs" >&2
    exit 1
fi

RUN_DIR="${PROJECT_ROOT}/runs/${RUN_NAME}"
CKPT_DIR="${CKPT_ROOT}/${RUN_NAME}"
DIAG_DIR="${RUN_DIR}/reward_diagnostics"
mkdir -p "${RUN_DIR}" "${CKPT_DIR}" "${DIAG_DIR}"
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
AGENT_LOOP_CONFIG=${AGENT_LOOP_CONFIG}
DEFAULT_AGENT_LOOP=${DEFAULT_AGENT_LOOP}
CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE}
REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS}
GROUP_TIMEOUT_S=${GROUP_TIMEOUT_S}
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
OVERLONG_BUFFER_LEN=${OVERLONG_BUFFER_LEN}
HEALTH_ENABLED=${HEALTH_ENABLED}
HEALTH_SLICE_PATH=${HEALTH_SLICE_PATH}
HEALTH_OUTPUT_DIR=${HEALTH_OUTPUT_DIR}
HEALTH_INTERVAL=${HEALTH_INTERVAL}
HEALTH_SLICE_SIZE=${HEALTH_SLICE_SIZE}
HEALTH_ROLLOUTS_PER_QUESTION=${HEALTH_ROLLOUTS_PER_QUESTION}
HEALTH_CONCURRENCY=${HEALTH_CONCURRENCY}
HEALTH_SOLVE_MAX_TOKENS=${HEALTH_SOLVE_MAX_TOKENS}
HEALTH_SCORING_MAX_TOKENS=${HEALTH_SCORING_MAX_TOKENS}
HEALTH_REASK_MAX_TOKENS=${HEALTH_REASK_MAX_TOKENS}
HEALTH_SEED=${HEALTH_SEED}
HEALTH_TEMPERATURE=${HEALTH_TEMPERATURE}
EOF

# Tee everything to the run log while keeping the exit code.
if [[ "${RUBRIC_LOG_TEE:-1}" == "1" ]]; then
    export RUBRIC_LOG_TEE=0
    exec > >(tee -a "${RUN_DIR}/train.log") 2>&1
fi

source /opt/dtk/env.sh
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
export CYGNUS_ROLLOUT_N="${ROLLOUT_N}"
export CYGNUS_GROUP_TIMEOUT_S="${GROUP_TIMEOUT_S}"
export CYGNUS_REWARD_DIAGNOSTICS_DIR="${DIAG_DIR}"
export CYGNUS_HEALTH_ENABLED="${HEALTH_ENABLED}"
export CYGNUS_HEALTH_SLICE_PATH="${HEALTH_SLICE_PATH}"
export CYGNUS_HEALTH_OUTPUT_DIR="${HEALTH_OUTPUT_DIR}"
export CYGNUS_HEALTH_INTERVAL="${HEALTH_INTERVAL}"
export CYGNUS_HEALTH_SLICE_SIZE="${HEALTH_SLICE_SIZE}"
export CYGNUS_HEALTH_ROLLOUTS_PER_QUESTION="${HEALTH_ROLLOUTS_PER_QUESTION}"
export CYGNUS_HEALTH_CONCURRENCY="${HEALTH_CONCURRENCY}"
export CYGNUS_HEALTH_SOLVE_MAX_TOKENS="${HEALTH_SOLVE_MAX_TOKENS}"
export CYGNUS_HEALTH_SCORING_MAX_TOKENS="${HEALTH_SCORING_MAX_TOKENS}"
export CYGNUS_HEALTH_REASK_MAX_TOKENS="${HEALTH_REASK_MAX_TOKENS}"
export CYGNUS_HEALTH_SEED="${HEALTH_SEED}"
export CYGNUS_HEALTH_TEMPERATURE="${HEALTH_TEMPERATURE}"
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
    echo "agent_loop_config=${AGENT_LOOP_CONFIG}"
    echo "default_agent_loop=${DEFAULT_AGENT_LOOP}"
    echo "confidence_source=${CONFIDENCE_SOURCE} reward_num_workers=${REWARD_NUM_WORKERS} group_timeout_s=${GROUP_TIMEOUT_S}"
    echo "health_enabled=${HEALTH_ENABLED} health_interval=${HEALTH_INTERVAL} health_slice_size=${HEALTH_SLICE_SIZE} health_k=${HEALTH_ROLLOUTS_PER_QUESTION} health_concurrency=${HEALTH_CONCURRENCY}"
    echo "health_slice=${HEALTH_SLICE_PATH} health_output=${HEALTH_OUTPUT_DIR}"
    echo "health_solve_max_tokens=${HEALTH_SOLVE_MAX_TOKENS} health_scoring_max_tokens=${HEALTH_SCORING_MAX_TOKENS} health_reask_max_tokens=${HEALTH_REASK_MAX_TOKENS} health_seed=${HEALTH_SEED} health_temperature=${HEALTH_TEMPERATURE}"
    echo "train_batch=${TRAIN_BATCH} rollout_n=${ROLLOUT_N} mini_batch=${MINI_BATCH} micro_batch=${MICRO_BATCH} sequences_per_step=${SEQUENCES_PER_STEP}"
    echo "max_prompt_len=${MAX_PROMPT_LEN} max_response_len=${MAX_RESPONSE_LEN} max_model_len=${MAX_MODEL_LEN}"
    echo "total_steps=${TOTAL_STEPS} save_freq=${SAVE_FREQ}"
    echo "tensor_parallel=${TENSOR_PARALLEL} gpu_mem_util=${GPU_MEM_UTIL} optimizer_offload=${OPTIMIZER_OFFLOAD} fsdp_offload_policy=${FSDP_OFFLOAD_POLICY}"
    echo "pytorch_alloc_conf=${PYTORCH_ALLOC_CONF}"
echo "run_time_overlong_args=max_resp_len=${MAX_RESPONSE_LEN},buffer_len=${OVERLONG_BUFFER_LEN:-0}"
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

# DAPO's overlong penalty is defined for the paper's 4096-token response
# limit. Smoke runs lower data.max_response_length, so scale the buffer and
# the limit the penalty reads to the run-time response length. Leave
# OVERLONG_BUFFER_LEN empty for GRPO and GSPO.
OVERLONG_ARGS=()
if [[ -n "${OVERLONG_BUFFER_LEN}" ]]; then
    OVERLONG_ARGS+=(
        "reward.reward_kwargs.max_resp_len=${MAX_RESPONSE_LEN}"
        "reward.reward_kwargs.overlong_buffer_cfg.len=${OVERLONG_BUFFER_LEN}"
    )
fi

ray stop --force >/dev/null 2>&1 || true

echo "RUN ${RUN_NAME}"
echo "RUN_DIR ${RUN_DIR}"
echo "CKPT_DIR ${CKPT_DIR}"
echo "DIAG_DIR ${DIAG_DIR}"

/usr/bin/python3 -m verl.trainer.main_ppo \
    --config-path=config \
    --config-name=ppo_trainer \
    "${RECIPE_ARGS[@]}" \
    "${OVERLONG_ARGS[@]}" \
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
    actor_rollout_ref.rollout.agent.default_agent_loop="${DEFAULT_AGENT_LOOP}" \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="${AGENT_LOOP_CONFIG}" \
    +actor_rollout_ref.rollout.agent.agent_loop_manager_class="cygnus.adapters.health.HealthAgentLoopManager" \
    reward.num_workers="${REWARD_NUM_WORKERS}" \
    reward.reward_manager.source=importlib \
    reward.reward_manager.name=VerlRewardManager \
    reward.reward_manager.module.path="${REPO_ROOT}/cygnus/adapters/verl_reward.py" \
    trainer.critic_warmup=0 \
    trainer.logger=[console,file] \
    trainer.project_name=cygnus-t5-rubric-rlcr \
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
    +ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="${PYTHONPATH}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_CONFIDENCE_SOURCE="${CONFIDENCE_SOURCE}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_ROLLOUT_N=\"${ROLLOUT_N}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_GROUP_TIMEOUT_S=\"${GROUP_TIMEOUT_S}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_DIAGNOSTICS_DIR="${DIAG_DIR}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_ENABLED=\"${HEALTH_ENABLED}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_SLICE_PATH="${HEALTH_SLICE_PATH}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_OUTPUT_DIR="${HEALTH_OUTPUT_DIR}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_INTERVAL=\"${HEALTH_INTERVAL}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_SLICE_SIZE=\"${HEALTH_SLICE_SIZE}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_ROLLOUTS_PER_QUESTION=\"${HEALTH_ROLLOUTS_PER_QUESTION}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_CONCURRENCY=\"${HEALTH_CONCURRENCY}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_SOLVE_MAX_TOKENS=\"${HEALTH_SOLVE_MAX_TOKENS}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_SCORING_MAX_TOKENS=\"${HEALTH_SCORING_MAX_TOKENS}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_REASK_MAX_TOKENS=\"${HEALTH_REASK_MAX_TOKENS}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_SEED=\"${HEALTH_SEED}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_TEMPERATURE=\"${HEALTH_TEMPERATURE}\" \
    hydra.run.dir="${RUN_DIR}/hydra"

/usr/bin/python3 "${REPO_ROOT}/scripts/summarize_reward_diagnostics.py" \
    "${DIAG_DIR}" "${RUN_DIR}/reward_summary.json"
/usr/bin/python3 "${REPO_ROOT}/scripts/summarize_scoring_costs.py" \
    "${RUN_DIR}/reward_summary.json" "${RUN_DIR}/metrics.jsonl" \
    "${RUN_DIR}/scoring_costs.json"
if [[ -f "${HEALTH_OUTPUT_DIR}/health_summary.json" ]]; then
    echo "HEALTH_SUMMARY ${HEALTH_OUTPUT_DIR}/health_summary.json"
    cat "${HEALTH_OUTPUT_DIR}/health_summary.json"
fi

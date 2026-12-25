#!/usr/bin/env bash
# Minimal GRPO baseline on 8 DCU cards with verl-das (verl 0.9 + FSDP2 + vLLM).
#
# Run name is <time>-<short sha>. The script freezes itself into
# runs/<run>/launch.sh with the run name pinned, writes logs, metrics,
# the Hydra config and per-rank checkpoints under the project root.
#
# Overridable environment variables:
#   RUN_NAME, PROJECT_ROOT, VERL_DAS_ROOT, MODEL_PATH, DATA_DIR,
#   TOTAL_STEPS, SAVE_FREQ, TRAIN_BATCH, ROLLOUT_N, MINI_BATCH,
#   MAX_PROMPT_LEN, MAX_RESPONSE_LEN, GPU_MEM_UTIL
set -eo pipefail

SCRIPT_PATH=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}
VERL_DAS_ROOT=${VERL_DAS_ROOT:-${PROJECT_ROOT}/src/third_party/verl-das}
# Qwen2.5-0.5B is a base (non-chat) checkpoint. verl's single-turn agent loop
# always applies the tokenizer chat template, and the stock Qwen chat template
# makes the base model emit degenerate GSM8K completions (zero exact matches).
# The -raw directory symlinks the same weights and supplies a no-op template.
MODEL_PATH=${MODEL_PATH:-${PROJECT_ROOT}/data/models/Qwen2.5-0.5B-raw}
DATA_DIR=${DATA_DIR:-${PROJECT_ROOT}/data/gsm8k}
RUN_SHA=${RUN_SHA:-$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo nogit)}
RUN_NAME=${RUN_NAME:-$(date +%Y%m%d-%H%M%S)-${RUN_SHA}}
TOTAL_STEPS=${TOTAL_STEPS:-12}
SAVE_FREQ=${SAVE_FREQ:-10}
TRAIN_BATCH=${TRAIN_BATCH:-8}
ROLLOUT_N=${ROLLOUT_N:-4}
MINI_BATCH=${MINI_BATCH:-8}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-512}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-512}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.30}

RUN_DIR="${PROJECT_ROOT}/runs/${RUN_NAME}"
CKPT_DIR="${PROJECT_ROOT}/checkpoints/${RUN_NAME}"
bash "${REPO_ROOT}/scripts/check_experiment_release.sh"
mkdir -p "${RUN_DIR}" "${CKPT_DIR}"
trap 'status=$?; echo "${status}" > "${RUN_DIR}/exit_code"' EXIT

# Freeze the run name and repo root into the per-run copy once. The copy is
# the auditable launch command for this run; re-running it from the run
# directory uses the same name and paths.
if [[ "${SCRIPT_PATH}" != "${RUN_DIR}/launch.sh" && ! -f "${RUN_DIR}/launch.sh" ]]; then
    cp "${SCRIPT_PATH}" "${RUN_DIR}/launch.sh"
    sed -i "s|^RUN_NAME=.*|RUN_NAME=\"${RUN_NAME}\"|" "${RUN_DIR}/launch.sh"
    sed -i "s|^REPO_ROOT=.*|REPO_ROOT=\"${REPO_ROOT}\"|" "${RUN_DIR}/launch.sh"
    chmod +x "${RUN_DIR}/launch.sh"
fi

# Tee everything to the run log while keeping the exit code.
if [[ "${GRPO_LOG_TEE:-1}" == "1" ]]; then
    export GRPO_LOG_TEE=0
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
export TOKENIZERS_PARALLELISM=true
export TRANSFORMERS_VERBOSITY=error
export VERL_FILE_LOGGER_PATH="${RUN_DIR}/metrics.jsonl"
export TENSORBOARD_DIR="${RUN_DIR}/tensorboard"
# Do not export HIP_VISIBLE_DEVICES: Ray assigns one card per actor.

{
    echo "run_name=${RUN_NAME}"
    echo "run_sha=${RUN_SHA}"
    echo "date=$(date -Is)"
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

ray stop --force >/dev/null 2>&1 || true

echo "RUN ${RUN_NAME}"
echo "RUN_DIR ${RUN_DIR}"
echo "CKPT_DIR ${CKPT_DIR}"

/usr/bin/python3 -m verl.trainer.main_ppo \
    --config-path=config \
    --config-name=ppo_trainer \
    data.train_files="${DATA_DIR}/train.parquet" \
    data.val_files="${DATA_DIR}/test.parquet" \
    data.train_batch_size="${TRAIN_BATCH}" \
    data.max_prompt_length="${MAX_PROMPT_LEN}" \
    data.max_response_length="${MAX_RESPONSE_LEN}" \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.shuffle=False \
    data.dataloader_num_workers=0 \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BATCH}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.param_offload=false \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEM_UTIL}" \
    actor_rollout_ref.rollout.free_cache_engine=false \
    +actor_rollout_ref.rollout.enable_sleep_mode=false \
    actor_rollout_ref.rollout.enforce_eager=True \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=false \
    algorithm.kl_ctrl.kl_coef=0.0 \
    trainer.critic_warmup=0 \
    trainer.logger=[console,file] \
    trainer.project_name=cygnus-t3-grpo \
    trainer.experiment_name="${RUN_NAME}" \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=8 \
    trainer.device=cuda \
    trainer.total_epochs=10 \
    trainer.total_training_steps="${TOTAL_STEPS}" \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.resume_mode=disable \
    trainer.default_local_dir="${CKPT_DIR}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES=cygnus.verlplugin \
    +ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="${PYTHONPATH}" \
    +ray_kwargs.ray_init.num_gpus=8 \
    +ray_kwargs.ray_init.runtime_env.env_vars.TRITON_HIP_CLANG_PATH=/opt/dtk/aillvm/bin/clang \
    +ray_kwargs.ray_init.runtime_env.env_vars.TRITON_HIP_LLD_PATH=/opt/dtk/aillvm/bin/ld.lld \
    +ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CUDART_SO_PATH=/opt/dtk/hip/lib/libgalaxyhip.so \
    hydra.run.dir="${RUN_DIR}/hydra"

#!/usr/bin/env bash
# HotPotQA-Modified asynchronous rubric-rlcr launcher on 8 DCU cards.
#
# This is an independent entry point from the Math launchers. It supports two
# declared modes only:
#   full  - the complete 312-step recipe (64 prompts x 32 rollouts).
#   smoke - the same method at 4 steps and 2 prompts x 32 rollouts, with an
#           independent run name and automatic resume disabled.
# Any other experiment mode, scale, reward shape, judge domain, synchronous
# switch, or env-var downgrade is rejected before a run directory is created.
#
# PRECHECK_ONLY=1 performs the read-only checks and exits before creating any
# run directory, applying framework patches, or starting Ray / vLLM / training.
# Run artifacts are written directly to the persistent layout:
#   ${PERSISTENT_ROOT}/cygnus/${RUN_NAME}/runs
#   ${PERSISTENT_ROOT}/cygnus/${RUN_NAME}/checkpoints
# with PERSISTENT_ROOT defaulting to /input2.
set -eo pipefail

SCRIPT_PATH=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
LAUNCHER_SCRIPT=${LAUNCHER_SCRIPT:-${SCRIPT_PATH}}
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}
VERL_DAS_ROOT=${VERL_DAS_ROOT:-${PROJECT_ROOT}/src/third_party/verl-das}
PERSISTENT_ROOT=${PERSISTENT_ROOT:-/input2}
RECIPE_PATH=${RECIPE_PATH:-${REPO_ROOT}/configs/verl/hotpotqa-async.yaml}
CYGNUS_PYTHON_PACKAGES=${CYGNUS_PYTHON_PACKAGES:-${PROJECT_ROOT}/python-packages}
INSTANCE_NAME=${INSTANCE_NAME:-$(hostname 2>/dev/null || echo unknown)}
DTK_ENV_PATH=${DTK_ENV_PATH:-/opt/dtk/env.sh}
EXPERIMENT_MODE=${EXPERIMENT_MODE:-full}
PRECHECK_ONLY=${PRECHECK_ONLY:-0}
PYTHON_EXECUTABLE=${PYTHON_EXECUTABLE:-/usr/bin/python3}
RUN_SHA=${RUN_SHA:-$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo nogit)}
RUN_NAME=${RUN_NAME:-hotpotqa-${EXPERIMENT_MODE}-$(date +%Y%m%d-%H%M%S)-${RUN_SHA}}

ROLLOUT_N=${ROLLOUT_N:-32}
MICRO_BATCH=${MICRO_BATCH:-1}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-3072}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-1536}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-7168}
CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-none}
REWARD_DOMAIN=${REWARD_DOMAIN:-qa}
REWARD_SHAPE=${REWARD_SHAPE:-paper}
REWARD_TAU=${REWARD_TAU:-}
DEFERRED_SCORING=${DEFERRED_SCORING:-1}
SCORING_MAX_TOKENS=${SCORING_MAX_TOKENS:-512}
SCORING_REASK_MAX_TOKENS=${SCORING_REASK_MAX_TOKENS:-20}
SCORING_CONCURRENCY=${SCORING_CONCURRENCY:-64}
REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-8}
HEALTH_ENABLED=${HEALTH_ENABLED:-0}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.35}
TENSOR_PARALLEL=${TENSOR_PARALLEL:-1}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-false}
FSDP_OFFLOAD_POLICY=${FSDP_OFFLOAD_POLICY:-true}

case "${EXPERIMENT_MODE}" in
    full)
        TOTAL_STEPS=${TOTAL_STEPS:-312}
        TRAIN_BATCH=${TRAIN_BATCH:-64}
        MINI_BATCH=${MINI_BATCH:-64}
        SAVE_FREQ=${SAVE_FREQ:-60}
        RESUME_MODE=${RESUME_MODE:-auto}
        ;;
    smoke)
        TOTAL_STEPS=${TOTAL_STEPS:-4}
        TRAIN_BATCH=${TRAIN_BATCH:-2}
        MINI_BATCH=${MINI_BATCH:-2}
        SAVE_FREQ=${SAVE_FREQ:-4}
        RESUME_MODE=${RESUME_MODE:-disable}
        ;;
    *)
        echo "ERROR: EXPERIMENT_MODE must be full or smoke, got '${EXPERIMENT_MODE}'" >&2
        exit 2
        ;;
esac

if [[ "${PRECHECK_ONLY}" != "0" && "${PRECHECK_ONLY}" != "1" ]]; then
    echo "ERROR: PRECHECK_ONLY must be 0 or 1" >&2
    exit 2
fi

if [[ "${EXPERIMENT_MODE}" == "full" ]]; then
    if (( TOTAL_STEPS != 312 || TRAIN_BATCH != 64 || ROLLOUT_N != 32 || MINI_BATCH != 64 || MICRO_BATCH != 1 || MAX_PROMPT_LEN != 3072 || MAX_RESPONSE_LEN != 1536 || SAVE_FREQ != 60 )); then
        echo "ERROR: the full HotPotQA recipe is fixed; the complete 312-step settings cannot be reduced or changed" >&2
        exit 2
    fi
    if (( MAX_MODEL_LEN < 7168 )); then
        echo "ERROR: the full HotPotQA scoring context budget must be at least 7168" >&2
        exit 2
    fi
    if [[ "${RESUME_MODE}" != "auto" ]]; then
        echo "ERROR: the full HotPotQA run requires RESUME_MODE=auto" >&2
        exit 2
    fi
else
    if (( TOTAL_STEPS != 4 || TRAIN_BATCH != 2 || ROLLOUT_N != 32 || MINI_BATCH != 2 || MICRO_BATCH != 1 || MAX_PROMPT_LEN != 3072 || MAX_RESPONSE_LEN != 1536 || SAVE_FREQ != 4 )); then
        echo "ERROR: the smoke HotPotQA run only scales to 4 steps and 2 prompts x 32 rollouts; other settings cannot change" >&2
        exit 2
    fi
    if (( MAX_MODEL_LEN < 7168 )); then
        echo "ERROR: the smoke HotPotQA scoring context budget must be at least 7168" >&2
        exit 2
    fi
    if [[ "${RESUME_MODE}" != "disable" ]]; then
        echo "ERROR: smoke HotPotQA runs forbid automatic resume; set RESUME_MODE=disable" >&2
        exit 2
    fi
fi

if [[ "${CONFIDENCE_SOURCE}" != "none" || "${REWARD_DOMAIN}" != "qa" || "${REWARD_SHAPE}" != "paper" || -n "${REWARD_TAU}" || "${DEFERRED_SCORING}" != "1" || "${SCORING_MAX_TOKENS}" != "512" || "${SCORING_REASK_MAX_TOKENS}" != "20" || "${SCORING_CONCURRENCY}" != "64" || "${REWARD_NUM_WORKERS}" != "8" ]]; then
    echo "ERROR: HotPotQA requires deferred QA scoring with confidence source none, paper reward shape, no tau, and 512/20/64 scoring budgets" >&2
    exit 2
fi
if [[ "${HEALTH_ENABLED}" != "0" ]]; then
    echo "ERROR: HotPotQA training health generation is disabled for the async path" >&2
    exit 2
fi
if [[ "${GPU_MEM_UTIL}" != "0.35" || "${TENSOR_PARALLEL}" != "1" || "${OPTIMIZER_OFFLOAD}" != "false" || "${FSDP_OFFLOAD_POLICY}" != "true" || "${PYTHON_EXECUTABLE}" != "/usr/bin/python3" ]]; then
    echo "ERROR: HotPotQA memory and Python contract fixes GPU_MEM_UTIL=0.35, TENSOR_PARALLEL=1, OPTIMIZER_OFFLOAD=false, FSDP_OFFLOAD_POLICY=true and PYTHON_EXECUTABLE=/usr/bin/python3" >&2
    exit 2
fi

if [[ -z "${RUN_NAME}" || "${RUN_NAME}" == *"/"* || "${RUN_NAME}" == *".."* ]]; then
    echo "ERROR: invalid run name '${RUN_NAME}'" >&2
    exit 2
fi
if [[ "${EXPERIMENT_MODE}" == "full" && "${RUN_NAME}" != hotpotqa-full-* ]]; then
    echo "ERROR: full HotPotQA runs require a run name starting with hotpotqa-full-" >&2
    exit 2
fi
if [[ "${EXPERIMENT_MODE}" == "smoke" && "${RUN_NAME}" != hotpotqa-smoke-* ]]; then
    echo "ERROR: smoke HotPotQA runs require an independent run name starting with hotpotqa-smoke-" >&2
    exit 2
fi

MODEL_PATH=${MODEL_PATH:?"set MODEL_PATH to the external model mount"}
DATA_DIR=${DATA_DIR:?"set DATA_DIR to the external dataset mount"}

if ! git -C "${REPO_ROOT}" rev-parse HEAD >/dev/null 2>&1; then
    echo "ERROR: source deployment has no Git revision: ${REPO_ROOT}" >&2
    exit 2
fi
source "${REPO_ROOT}/scripts/source_revision.sh"
SOURCE_REVISION=$(git -C "${REPO_ROOT}" rev-parse --short HEAD)
CYGNUS_SOURCE_REVISION=$(source_revision "${REPO_ROOT}")
export CYGNUS_SOURCE_REVISION
if [[ "${RUN_SHA}" != "${SOURCE_REVISION}" ]]; then
    echo "ERROR: RUN_SHA must match the deployed source revision ${SOURCE_REVISION}" >&2
    exit 2
fi

for SAFE_PATH in "${MODEL_PATH}" "${DATA_DIR}" "${PERSISTENT_ROOT}"; do
    case "${SAFE_PATH}" in
        ""|/|/root|/root/*|/tmp|/tmp/*)
            echo "ERROR: unsafe non-persistent path: ${SAFE_PATH}" >&2
            exit 2
            ;;
        /*) ;;
        *)
            echo "ERROR: every model, data, and output path must be absolute: ${SAFE_PATH}" >&2
            exit 2
            ;;
    esac
done
if [[ ! -r "${MODEL_PATH}" ]]; then
    echo "ERROR: model path is not readable: ${MODEL_PATH}" >&2
    exit 2
fi
if [[ ! -r "${DATA_DIR}/train.parquet" || ! -r "${DATA_DIR}/test.parquet" ]]; then
    echo "ERROR: dataset parquet files are not readable under ${DATA_DIR}" >&2
    exit 2
fi
if [[ ! -d "${PERSISTENT_ROOT}" || ! -w "${PERSISTENT_ROOT}" ]]; then
    echo "ERROR: PERSISTENT_ROOT must be an existing writable external mount: ${PERSISTENT_ROOT}" >&2
    exit 2
fi
if [[ ! -r "${RECIPE_PATH}" || ! -f "${LAUNCHER_SCRIPT}" ]]; then
    echo "ERROR: recipe or launcher script is not readable" >&2
    exit 2
fi
if [[ ! -r "${REPO_ROOT}/cygnus/adapters/deferred_sampling.py" || ! -r "${REPO_ROOT}/cygnus/adapters/verl_reward.py" ]]; then
    echo "ERROR: deferred sampler or reward manager source is missing" >&2
    exit 2
fi
if [[ ! -d "${CYGNUS_PYTHON_PACKAGES}" ]]; then
    echo "ERROR: verified project Python package directory is missing: ${CYGNUS_PYTHON_PACKAGES}" >&2
    exit 2
fi
if [[ ! -d "${VERL_DAS_ROOT}/third_party/verl/verl" ]]; then
    echo "ERROR: pinned verl-das base is missing: ${VERL_DAS_ROOT}" >&2
    exit 2
fi

if ! source "${DTK_ENV_PATH}" 2>/dev/null; then
    echo "ERROR: cannot source the DCU environment: ${DTK_ENV_PATH}" >&2
    exit 2
fi

CYGNUS_ROOT="${PERSISTENT_ROOT}/cygnus"
RUN_DIR="${CYGNUS_ROOT}/${RUN_NAME}/runs"
CKPT_DIR="${CYGNUS_ROOT}/${RUN_NAME}/checkpoints"
DIAG_DIR="${RUN_DIR}/reward_diagnostics"
PLACEHOLDER_DIAG_DIR="${RUN_DIR}/reward_diagnostics_rollout"
EVIDENCE_DIR="${RUN_DIR}/deferred_scoring"
LAUNCH_RECORD="${RUN_DIR}/launch_record.json"
LAUNCH_ENV="${RUN_DIR}/launch_env.txt"
RECIPE_OVERRIDES="${RUN_DIR}/recipe_overrides.txt"
FROZEN_SCRIPT="${RUN_DIR}/launch.sh"

export VLLM_PLUGINS=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CYGNUS_PYTHON_PACKAGES}:${REPO_ROOT}:${VERL_DAS_ROOT}:${VERL_DAS_ROOT}/third_party/verl${PYTHONPATH:+:${PYTHONPATH}}"
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export VLLM_CUDART_SO_PATH=/opt/dtk/hip/lib/libgalaxyhip.so
export TRITON_HIP_CLANG_PATH=/opt/dtk/aillvm/bin/clang
export TRITON_HIP_LLD_PATH=/opt/dtk/aillvm/bin/ld.lld
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export OMP_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=true
export TRANSFORMERS_VERBOSITY=error

export EXPERIMENT_MODE RUN_NAME RUN_SHA CYGNUS_SOURCE_REVISION INSTANCE_NAME
export REPO_ROOT PROJECT_ROOT VERL_DAS_ROOT CYGNUS_PYTHON_PACKAGES
export MODEL_PATH DATA_DIR PERSISTENT_ROOT RECIPE_PATH LAUNCHER_SCRIPT
export PYTHON_EXECUTABLE TOTAL_STEPS SAVE_FREQ TRAIN_BATCH ROLLOUT_N MINI_BATCH
export MICRO_BATCH MAX_PROMPT_LEN MAX_RESPONSE_LEN MAX_MODEL_LEN RESUME_MODE
export HEALTH_ENABLED CONFIDENCE_SOURCE REWARD_DOMAIN REWARD_SHAPE REWARD_TAU
export DEFERRED_SCORING SCORING_MAX_TOKENS SCORING_REASK_MAX_TOKENS
export SCORING_CONCURRENCY REWARD_NUM_WORKERS GPU_MEM_UTIL TENSOR_PARALLEL
export OPTIMIZER_OFFLOAD FSDP_OFFLOAD_POLICY

if ! "${PYTHON_EXECUTABLE}" \
    "${REPO_ROOT}/scripts/render_verl_recipe.py" "${RECIPE_PATH}" \
    --require-full-hotpotqa >/dev/null; then
    echo "ERROR: recipe does not match the complete HotPotQA contract" >&2
    exit 2
fi

if ! "${PYTHON_EXECUTABLE}" \
    "${REPO_ROOT}/scripts/precheck_hotpotqa.py"; then
    echo "ERROR: HotPotQA precheck failed; no run directory, Ray process, or training resource was created" >&2
    exit 2
fi

if [[ "${PRECHECK_ONLY}" == "1" ]]; then
    echo "PRECHECK OK: complete HotPotQA recipe and read-only host checks passed"
    exit 0
fi

VERL_DAS_ROOT="${VERL_DAS_ROOT}" CHECK_ONLY=0 bash "${REPO_ROOT}/scripts/apply_dcu_patches.sh"

if ! "${PYTHON_EXECUTABLE}" \
    "${REPO_ROOT}/scripts/prepare_hotpotqa_run.py"; then
    echo "ERROR: cannot prepare or resume the frozen HotPotQA launch record" >&2
    exit 2
fi

for REQUIRED_PATH in "${LAUNCH_RECORD}" "${LAUNCH_ENV}" "${RECIPE_OVERRIDES}" "${FROZEN_SCRIPT}" "${RUN_DIR}/frozen_artifacts.json" "${RUN_DIR}/launch_history.jsonl" "${RUN_DIR}" "${CKPT_DIR}" "${DIAG_DIR}" "${PLACEHOLDER_DIAG_DIR}" "${EVIDENCE_DIR}"; do
    if [[ ! -e "${REQUIRED_PATH}" ]]; then
        echo "ERROR: prepared HotPotQA launch artifact is missing: ${REQUIRED_PATH}" >&2
        exit 2
    fi
done

REQUIRED_OVERRIDES=(
    "trainer.max_actor_ckpt_to_keep=1000"
    "trainer.del_local_ckpt_after_load=False"
    "trainer.save_freq=${SAVE_FREQ}"
    "trainer.resume_mode=${RESUME_MODE}"
    "trainer.total_training_steps=${TOTAL_STEPS}"
    "trainer.default_local_dir=${CKPT_DIR}"
    "trainer.v1.trainer_mode=colocate_async"
    "+actor_rollout_ref.rollout.enable_sleep_mode=false"
    "algorithm.rollout_correction.rollout_is=token"
    "algorithm.rollout_correction.rollout_is_threshold=2.0"
    "algorithm.rollout_correction.rollout_is_batch_normalize=false"
    "reward.num_workers=${REWARD_NUM_WORKERS}"
    "trainer.v1.sampler.custom_sampler.name=CygnusDeferredScoringReplayBuffer"
)
for REQUIRED_OVERRIDE in "${REQUIRED_OVERRIDES[@]}"; do
    if ! grep -qxF "${REQUIRED_OVERRIDE}" "${RECIPE_OVERRIDES}"; then
        echo "ERROR: frozen recipe overrides are missing required line: ${REQUIRED_OVERRIDE}" >&2
        exit 2
    fi
done
RECIPE_ARGS=()
while IFS= read -r RECIPE_LINE; do
    RECIPE_ARGS+=("${RECIPE_LINE}")
done < "${RECIPE_OVERRIDES}"

export CYGNUS_CONFIDENCE_SOURCE="${CONFIDENCE_SOURCE}"
export CYGNUS_ROLLOUT_N="${ROLLOUT_N}"
export CYGNUS_REWARD_DOMAIN="${REWARD_DOMAIN}"
export CYGNUS_REWARD_SHAPE=paper
unset CYGNUS_REWARD_TAU
export CYGNUS_DEFERRED_SCORING="${DEFERRED_SCORING}"
export CYGNUS_DEFERRED_SCORING_DIR="${EVIDENCE_DIR}"
export CYGNUS_DEFERRED_DIAGNOSTICS_DIR="${DIAG_DIR}"
export CYGNUS_REWARD_DIAGNOSTICS_DIR="${PLACEHOLDER_DIAG_DIR}"
export CYGNUS_SCORING_MAX_TOKENS="${SCORING_MAX_TOKENS}"
export CYGNUS_SCORING_REASK_MAX_TOKENS="${SCORING_REASK_MAX_TOKENS}"
export CYGNUS_SCORING_CONCURRENCY="${SCORING_CONCURRENCY}"
export CYGNUS_RUN_NAME="${RUN_NAME}"
export CYGNUS_HEALTH_ENABLED="${HEALTH_ENABLED}"
export VERL_FILE_LOGGER_PATH="${RUN_DIR}/metrics.jsonl"
export TENSORBOARD_DIR="${RUN_DIR}/tensorboard"

HY_SMI_LOG="${RUN_DIR}/hy_smi.log"
HY_SMI_INTERVAL=${HY_SMI_INTERVAL:-10}
HY_SMI_BINARY=${HY_SMI_BINARY:-hy-smi}
HY_SMI_SAMPLER_PID=""

start_device_sampler() {
    "${PYTHON_EXECUTABLE}" \
        "${REPO_ROOT}/scripts/sample_hotpotqa_devices.py" \
        --log "${HY_SMI_LOG}" --interval "${HY_SMI_INTERVAL}" \
        --hy-smi "${HY_SMI_BINARY}" \
        >> "${HY_SMI_LOG}" 2>&1 &
    HY_SMI_SAMPLER_PID=$!
    echo "DEVICE_SAMPLER pid=${HY_SMI_SAMPLER_PID} log=${HY_SMI_LOG} interval=${HY_SMI_INTERVAL}"
}

stop_device_sampler() {
    if [[ -n "${HY_SMI_SAMPLER_PID:-}" ]]; then
        if ! kill -TERM "${HY_SMI_SAMPLER_PID}" 2>/dev/null; then
            echo "[device-sampler] stop signal failed for pid ${HY_SMI_SAMPLER_PID}" >> "${HY_SMI_LOG}"
        fi
        if ! wait "${HY_SMI_SAMPLER_PID}" 2>/dev/null; then
            :
        fi
        HY_SMI_SAMPLER_PID=""
    fi
}

rm -f "${RUN_DIR}/exit_code"
finish_run() {
    status=$?
    stop_device_sampler
    if [[ -f "${LAUNCH_RECORD}" ]]; then
        finalize_status=0
        "${PYTHON_EXECUTABLE}" \
            "${REPO_ROOT}/scripts/finalize_hotpotqa_run.py" \
            "${RUN_DIR}" --training-exit-code "${status}" ||
            finalize_status=$?
        if (( finalize_status != 0 )); then
            echo "ERROR: HotPotQA summaries or report failed; diagnostics in ${RUN_DIR}/postprocess.log and ${RUN_DIR}/postprocess_status.json" >&2
            if (( status == 0 )); then
                echo "1" > "${RUN_DIR}/exit_code"
                status=1
            elif [[ ! -f "${RUN_DIR}/exit_code" ]]; then
                echo "${status}" > "${RUN_DIR}/exit_code"
            fi
        fi
    else
        echo "${status}" > "${RUN_DIR}/exit_code"
    fi
    exit "${status}"
}
trap finish_run EXIT
start_device_sampler

if [[ "${HOTPOTQA_LOG_TEE:-${RUBRIC_LOG_TEE:-1}}" == "1" ]]; then
    export HOTPOTQA_LOG_TEE=0
    exec > >(tee -a "${RUN_DIR}/train.log") 2>&1
fi

echo "RUN ${RUN_NAME}"
echo "RUN_DIR ${RUN_DIR}"
echo "CKPT_DIR ${CKPT_DIR}"
echo "DIAG_DIR ${DIAG_DIR}"
echo "EVIDENCE_DIR ${EVIDENCE_DIR}"

TRAIN_STATUS=0
PYTHONPATH="${REPO_ROOT}:${PYTHONPATH}" "${PYTHON_EXECUTABLE}" \
    -m verl.trainer.main_ppo \
    --config-path=config \
    --config-name=ppo_trainer \
    "${RECIPE_ARGS[@]}" || TRAIN_STATUS=$?

if (( TRAIN_STATUS == 0 )); then
    FINAL_CKPT_DIR="${CKPT_DIR}/global_step_${TOTAL_STEPS}"
    if [[ ! -d "${FINAL_CKPT_DIR}" ]]; then
        echo "ERROR: final checkpoint was not saved at ${FINAL_CKPT_DIR}; verl v1 saves on is_last_step, so the run did not complete its last step checkpoint" >&2
        TRAIN_STATUS=1
    fi
fi
exit "${TRAIN_STATUS}"

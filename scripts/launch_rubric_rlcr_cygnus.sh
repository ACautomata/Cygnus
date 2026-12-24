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
# The full mode accepts only the complete 234-step Math experiment. The
# explicit st-pilot mode performs one shared ST actor update for #150; it is
# never a substitute for the full experiment.
# PRECHECK_ONLY=1 performs read-only checks and exits before any run directory,
# framework patch, Ray process, vLLM server, or training process is started.
#
# Overridable environment variables:
#   EXPERIMENT_MODE (full or st-pilot; pilot requires SCORING_ARM=rubric-rlcr-st),
#   PRECHECK_ONLY, RUN_NAME, RUN_SHA,
#   PROJECT_ROOT, VERL_DAS_ROOT, MODEL_PATH,
#   DATA_DIR, CKPT_ROOT, RUN_ROOT, RECIPE_PATH, AGENT_LOOP_CONFIG,
#   DEFAULT_AGENT_LOOP, TOTAL_STEPS, SAVE_FREQ, RESUME_MODE,
#   TRAIN_BATCH, ROLLOUT_N, MINI_BATCH, MICRO_BATCH, MAX_PROMPT_LEN,
#   MAX_RESPONSE_LEN, MAX_MODEL_LEN, GPU_MEM_UTIL, TENSOR_PARALLEL,
#   OPTIMIZER_OFFLOAD, FSDP_OFFLOAD_POLICY, REWARD_NUM_WORKERS,
#   GROUP_TIMEOUT_S, HEALTH_ENABLED, HEALTH_SLICE_PATH, HEALTH_INTERVAL,
#   HEALTH_SLICE_SIZE, HEALTH_ROLLOUTS_PER_QUESTION, HEALTH_CONCURRENCY,
#   HEALTH_SOLVE_MAX_TOKENS, OVERLONG_BUFFER_LEN,
#   REWARD_ARM (empty = the current run; a = paper shape, b = bimodal shape),
#   REWARD_TAU (only for REWARD_ARM=b; defaults to 0.2),
#   ARM_RECORD_DIR (required by REWARD_ARM: one shared persistent directory
#     outside RUN_DIR where both arms record their deployment; give each
#     experiment, including each tau of a scan, its own directory),
#   SCORING_ARM (empty = the existing rubric-rlcr arm; rubric-rlcr-st selects
#     the synchronous dual-segment scoring-gradient arm; it cannot be combined
#     with REWARD_ARM or deferred scoring). AGENT_LOOP_MANAGER_CLASS is pinned
#     per arm (the health manager for the old arm, the dual segment manager
#     for the st arm); any other value is rejected in full mode.
# Internal CHECK_ONLY=1 is used by the audited verl patch validator.
set -eo pipefail

SCRIPT_PATH=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
if [[ -n "${REPO_ROOT:-}" ]]; then
    REPO_ROOT=$(cd "${REPO_ROOT}" && pwd)
elif [[ "${SCRIPT_PATH%/*}" == */scripts ]]; then
    REPO_ROOT=$(cd "${SCRIPT_PATH%/*}/.." && pwd)
else
    echo "ERROR: a relocated or frozen launcher requires REPO_ROOT" >&2
    exit 2
fi
if [[ "${SCORING_ARM:-}" == "rubric-rlcr-st" && ! -f "${REPO_ROOT}/scripts/scoring_arm_provenance.py" ]]; then
    echo "ERROR: REPO_ROOT does not contain the deployed scoring provenance: ${REPO_ROOT}" >&2
    exit 2
fi
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}
VERL_DAS_ROOT=${VERL_DAS_ROOT:-${PROJECT_ROOT}/src/third_party/verl-das}
PATCH_STATE_CHECKED=0
MODEL_PATH=${MODEL_PATH:?"set MODEL_PATH to the external model mount"}
if [[ "${SCRIPT_PATH}" == */runs/launch.sh && ! -f "${REPO_ROOT}/scripts/scoring_arm_provenance.py" ]]; then
    echo "ERROR: frozen launcher does not name the deployed source tree: ${REPO_ROOT}" >&2
    exit 2
fi
DATA_DIR=${DATA_DIR:?"set DATA_DIR to the external dataset mount"}
SCORING_ARM=${SCORING_ARM:-}
SEGMENT_LOSS_MODE=${SEGMENT_LOSS_MODE:-}
# An old-arm launch must not inherit the previous arm's runtime switches.
# The ST branch below derives every value from its own versioned provenance.
unset CYGNUS_SCORING_ARM CYGNUS_RUBRIC_VERSION CYGNUS_SCORING_PROMPT_HASH
unset CYGNUS_SCORING_TEMPERATURE CYGNUS_SCORING_TOP_P CYGNUS_SCORING_LOSS_WEIGHT
unset CYGNUS_SEGMENT_LOSS_MODE CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR
if [[ "${SCORING_ARM}" == "rubric-rlcr-st" ]]; then
    RECIPE_PATH=${RECIPE_PATH:-${REPO_ROOT}/configs/verl/rubric-rlcr-st.yaml}
    SEGMENT_LOSS_MODE="joint_token_mean"
    AGENT_LOOP_CONFIG=${AGENT_LOOP_CONFIG:-${REPO_ROOT}/configs/verl/scoring_training_agent_loop.yaml}
    DEFAULT_AGENT_LOOP=${DEFAULT_AGENT_LOOP:-scoring_training_agent}
AGENT_LOOP_MANAGER_CLASS=${AGENT_LOOP_MANAGER_CLASS:-cygnus.adapters.dual_segment_training.DualSegmentAgentLoopManager}
else
    RECIPE_PATH=${RECIPE_PATH:-${REPO_ROOT}/configs/verl/rubric-rlcr.yaml}
    AGENT_LOOP_CONFIG=${AGENT_LOOP_CONFIG:-${REPO_ROOT}/configs/verl/rubric_agent_loop.yaml}
    DEFAULT_AGENT_LOOP=${DEFAULT_AGENT_LOOP:-rubric_agent}
AGENT_LOOP_MANAGER_CLASS=${AGENT_LOOP_MANAGER_CLASS:-cygnus.adapters.health.HealthAgentLoopManager}
fi
CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-scoring_segment}
REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}
# Empty keeps the current single-run behavior. ``a``/``b`` run one arm of the
# spec #89 validation experiment; the only difference between them is the shape.
REWARD_ARM=${REWARD_ARM:-}
REWARD_TAU=${REWARD_TAU:-}
ARM_RECORD_DIR=${ARM_RECORD_DIR:-}
GROUP_TIMEOUT_S=${GROUP_TIMEOUT_S:-600}
EXPERIMENT_MODE=${EXPERIMENT_MODE:-full}
ST_GRADIENT_PILOT=0
ST_PILOT=0
if [[ "${EXPERIMENT_MODE}" == "st-pilot" ]]; then
    ST_PILOT=1
fi
PRECHECK_ONLY=${PRECHECK_ONLY:-0}
PLAN_ONLY=${PLAN_ONLY:-0}
PYTHON_BIN=${PYTHON_BIN:-/usr/bin/python3}
REQUIRE_FULL_MATH=1
RUN_SHA=${RUN_SHA:-$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo nogit)}
RUN_NAME=${RUN_NAME:-rubric-rlcr-$(date +%Y%m%d-%H%M%S)-${RUN_SHA}}
if [[ "${ST_PILOT}" == "1" ]]; then
    TOTAL_STEPS=${TOTAL_STEPS:-1}
    SAVE_FREQ=${SAVE_FREQ:-1}
else
    TOTAL_STEPS=${TOTAL_STEPS:-234}
    SAVE_FREQ=${SAVE_FREQ:-10}
fi
if [[ "${ST_PILOT}" == "1" ]]; then
    RESUME_MODE=${RESUME_MODE:-disable}
else
    RESUME_MODE=${RESUME_MODE:-auto}
fi
if [[ "${ST_PILOT}" == "1" ]]; then
    TRAIN_BATCH=${TRAIN_BATCH:-1}
    ROLLOUT_N=${ROLLOUT_N:-8}
else
    TRAIN_BATCH=${TRAIN_BATCH:-64}
    ROLLOUT_N=${ROLLOUT_N:-32}
fi
MINI_BATCH=${MINI_BATCH:-${TRAIN_BATCH}}
# verl multiplies ppo_mini_batch_size by rollout.n to get the number of
# samples in one optimizer step. The st arm expands each rollout into a solve
# row and a scoring row (2048 -> 4096 rows), so it doubles the mini batch to
# keep one optimizer step per global step like the old arm. The old arm's
# default stays the recipe's 64.
if [[ "${SCORING_ARM}" == "rubric-rlcr-st" ]]; then
    PPO_MINI_BATCH_SIZE=$((MINI_BATCH * 2))
else
    PPO_MINI_BATCH_SIZE=${MINI_BATCH}
fi
MICRO_BATCH=${MICRO_BATCH:-1}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-1024}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-4096}
# The rubric scoring request carries the solve segment twice — the assistant
# turn plus the verbatim quote in the rubric turn — followed by the rubric
# text and a 512-token scoring completion, so the default budgets two
# response copies. The old single-copy budget made the rollout server reject
# the longest solutions, which then fell back to group imputation instead of
# being scored.
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MAX_PROMPT_LEN + 2 * MAX_RESPONSE_LEN + 1024))}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.30}
TENSOR_PARALLEL=${TENSOR_PARALLEL:-1}
# verl 0.9 FSDP2 disables optimizer_offload when CPUOffloadPolicy is active.
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-false}
FSDP_OFFLOAD_POLICY=${FSDP_OFFLOAD_POLICY:-true}
HEALTH_ENABLED=${HEALTH_ENABLED:-1}
HEALTH_SLICE_PATH=${HEALTH_SLICE_PATH:?"set HEALTH_SLICE_PATH to the external dataset mount"}
if [[ "${ST_PILOT}" == "1" ]]; then
    HEALTH_INTERVAL=${HEALTH_INTERVAL:-1}
    HEALTH_SLICE_SIZE=${HEALTH_SLICE_SIZE:-8}
else
    HEALTH_INTERVAL=${HEALTH_INTERVAL:-10}
    HEALTH_SLICE_SIZE=${HEALTH_SLICE_SIZE:-500}
fi
HEALTH_ROLLOUTS_PER_QUESTION=${HEALTH_ROLLOUTS_PER_QUESTION:-4}
HEALTH_CONCURRENCY=${HEALTH_CONCURRENCY:-64}
HEALTH_SOLVE_MAX_TOKENS=${HEALTH_SOLVE_MAX_TOKENS:-${MAX_RESPONSE_LEN}}
HEALTH_SCORING_MAX_TOKENS=${HEALTH_SCORING_MAX_TOKENS:-512}
HEALTH_REASK_MAX_TOKENS=${HEALTH_REASK_MAX_TOKENS:-20}
HEALTH_SEED=${HEALTH_SEED:-43}
HEALTH_TEMPERATURE=${HEALTH_TEMPERATURE:-0.7}
CKPT_ROOT=${CKPT_ROOT:?"set CKPT_ROOT to the external rw checkpoint mount"}
CYGNUS_CKPT_ROOT="${CKPT_ROOT}/cygnus"
RUN_ROOT="${CYGNUS_CKPT_ROOT}/${RUN_NAME}/runs"
OVERLONG_BUFFER_LEN=${OVERLONG_BUFFER_LEN:-}
CYGNUS_PYTHON_PACKAGES=${CYGNUS_PYTHON_PACKAGES:-${PROJECT_ROOT}/python-packages}
export VLLM_PLUGINS=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CYGNUS_PYTHON_PACKAGES}:${REPO_ROOT}:${VERL_DAS_ROOT}:${VERL_DAS_ROOT}/third_party/verl${PYTHONPATH:+:${PYTHONPATH}}"

case "${EXPERIMENT_MODE}" in
    full)
        if [[ -n "${CYGNUS_ST_GRADIENT_PILOT:-}" && "${CYGNUS_ST_GRADIENT_PILOT}" != "0" ]]; then
            echo "ERROR: full training rejects an ambient CYGNUS_ST_GRADIENT_PILOT; use a separate st-pilot run" >&2
            exit 2
        fi
        ST_GRADIENT_PILOT=0
        export CYGNUS_ST_GRADIENT_PILOT=0
        ;;
    st-pilot)
        if [[ "${SCORING_ARM}" != "rubric-rlcr-st" ]]; then
            echo "ERROR: EXPERIMENT_MODE=st-pilot requires SCORING_ARM=rubric-rlcr-st" >&2
            exit 2
        fi
        if [[ -n "${CYGNUS_ST_GRADIENT_PILOT:-}" && "${CYGNUS_ST_GRADIENT_PILOT}" != "1" ]]; then
            echo "ERROR: st-pilot fixes CYGNUS_ST_GRADIENT_PILOT=1" >&2
            exit 2
        fi
        ST_GRADIENT_PILOT=1
        export CYGNUS_ST_GRADIENT_PILOT=1
        ;;
    *)
        echo "ERROR: EXPERIMENT_MODE must be full or st-pilot, got '${EXPERIMENT_MODE}'" >&2
        exit 2
        ;;
esac
if [[ "${EXPERIMENT_MODE}" == "full" ]]; then
    if (( TOTAL_STEPS != 234 || TRAIN_BATCH != 64 || ROLLOUT_N != 32 || MINI_BATCH != 64 || MAX_PROMPT_LEN != 1024 || MAX_RESPONSE_LEN != 4096 || SAVE_FREQ != 10 || HEALTH_INTERVAL != 10 || HEALTH_SLICE_SIZE != 500 || HEALTH_SCORING_MAX_TOKENS != 512 )); then
        echo "ERROR: the full Math recipe is fixed; the complete Math settings cannot be reduced" >&2
        exit 2
    fi
    if (( MAX_MODEL_LEN < 10240 || HEALTH_SOLVE_MAX_TOKENS != 4096 || HEALTH_ROLLOUTS_PER_QUESTION != 4 )); then
        echo "ERROR: the full Math context and health generation budgets are fixed; the complete Math settings cannot be reduced" >&2
        exit 2
    fi
    if [[ "${SCORING_ARM}" == "rubric-rlcr-st" ]]; then
        if [[ "${AGENT_LOOP_MANAGER_CLASS}" != "cygnus.adapters.dual_segment_training.DualSegmentAgentLoopManager" ]]; then
            echo "ERROR: rubric-rlcr-st pins AGENT_LOOP_MANAGER_CLASS to cygnus.adapters.dual_segment_training.DualSegmentAgentLoopManager, got '${AGENT_LOOP_MANAGER_CLASS}'" >&2
            exit 2
        fi
        if [[ "${CONFIDENCE_SOURCE}" != "scoring_segment" || "${REWARD_NUM_WORKERS}" != "1" || "${DEFAULT_AGENT_LOOP}" != "scoring_training_agent" || "${AGENT_LOOP_CONFIG}" != "${REPO_ROOT}/configs/verl/scoring_training_agent_loop.yaml" || "${PPO_MINI_BATCH_SIZE}" != "128" || "${HEALTH_REASK_MAX_TOKENS}" != "20" || "${HEALTH_SEED}" != "43" || "${HEALTH_TEMPERATURE}" != "0.7" || "${OVERLONG_BUFFER_LEN}" != "" ]]; then
            echo "ERROR: the full rubric-rlcr-st method wiring is fixed; the complete Math settings cannot be changed" >&2
            exit 2
        fi
    else
        if [[ "${AGENT_LOOP_MANAGER_CLASS}" != "cygnus.adapters.health.HealthAgentLoopManager" ]]; then
            echo "ERROR: the rubric-rlcr arm pins AGENT_LOOP_MANAGER_CLASS to cygnus.adapters.health.HealthAgentLoopManager, got '${AGENT_LOOP_MANAGER_CLASS}'" >&2
            exit 2
        fi
        if [[ "${CONFIDENCE_SOURCE}" != "scoring_segment" || "${REWARD_NUM_WORKERS}" != "1" || "${DEFAULT_AGENT_LOOP}" != "rubric_agent" || "${AGENT_LOOP_CONFIG}" != "${REPO_ROOT}/configs/verl/rubric_agent_loop.yaml" || "${PPO_MINI_BATCH_SIZE}" != "64" || "${HEALTH_REASK_MAX_TOKENS}" != "20" || "${HEALTH_SEED}" != "43" || "${HEALTH_TEMPERATURE}" != "0.7" || "${OVERLONG_BUFFER_LEN}" != "" ]]; then
            echo "ERROR: the full rubric-rlcr method wiring is fixed; the complete Math settings cannot be changed" >&2
            exit 2
        fi
    fi
    if [[ "${HEALTH_ENABLED}" != "1" || "${RESUME_MODE}" != "auto" ]]; then
        echo "ERROR: the full Math experiment requires HEALTH_ENABLED=1 and RESUME_MODE=auto" >&2
        exit 2
    fi
    if [[ "${GPU_MEM_UTIL}" != "0.30" || "${TENSOR_PARALLEL}" != "1" || "${MICRO_BATCH}" != "1" ]]; then
        echo "ERROR: the complete Math memory contract fixes GPU_MEM_UTIL=0.30, TENSOR_PARALLEL=1 and MICRO_BATCH=1" >&2
        exit 2
    fi
    if [[ "${OPTIMIZER_OFFLOAD}" != "false" || "${FSDP_OFFLOAD_POLICY}" != "true" ]]; then
        echo "ERROR: FSDP2 CPUOffloadPolicy is required; verl disables optimizer_offload when it is active" >&2
        exit 2
    fi
fi
if [[ "${EXPERIMENT_MODE}" == "st-pilot" ]]; then
    if [[ "${AGENT_LOOP_MANAGER_CLASS}" != "cygnus.adapters.dual_segment_training.DualSegmentAgentLoopManager" ]]; then
        echo "ERROR: st-pilot pins the dual-segment TQ manager" >&2
        exit 2
    fi
    if [[ "${CONFIDENCE_SOURCE}" != "scoring_segment" || "${REWARD_NUM_WORKERS}" != "1" || "${DEFAULT_AGENT_LOOP}" != "scoring_training_agent" || "${AGENT_LOOP_CONFIG}" != "${REPO_ROOT}/configs/verl/scoring_training_agent_loop.yaml" || "${PPO_MINI_BATCH_SIZE}" != "$((MINI_BATCH * 2))" || "${RESUME_MODE}" != "disable" || "${OVERLONG_BUFFER_LEN}" != "" ]]; then
        echo "ERROR: st-pilot fixes the ST method wiring and requires RESUME_MODE=disable" >&2
        exit 2
    fi
    if [[ -n "${REWARD_ARM}" || "${CYGNUS_DEFERRED_SCORING:-}" == "1" ]]; then
        echo "ERROR: st-pilot cannot combine the bimodal or deferred scoring paths" >&2
        exit 2
    fi
    if (( TOTAL_STEPS != 1 || TRAIN_BATCH != 1 || ROLLOUT_N != 8 || MINI_BATCH != 1 || MAX_PROMPT_LEN != 1024 || MAX_RESPONSE_LEN != 4096 || SAVE_FREQ != 1 )); then
        echo "ERROR: st-pilot performs exactly one shared actor update with TRAIN_BATCH=1 ROLLOUT_N=8 MINI_BATCH=1 and the fixed sequence budgets" >&2
        exit 2
    fi
    if [[ "${HEALTH_ENABLED}" != "1" || "${HEALTH_SLICE_SIZE}" != "8" || "${HEALTH_INTERVAL}" != "1" || "${HEALTH_SCORING_MAX_TOKENS}" != "512" || "${HEALTH_ROLLOUTS_PER_QUESTION}" != "4" ]]; then
        echo "ERROR: st-pilot fixes HEALTH_ENABLED=1, an eight-question smoke slice and its scoring budget" >&2
        exit 2
    fi
    if [[ "${GPU_MEM_UTIL}" != "0.30" || "${TENSOR_PARALLEL}" != "1" || "${MICRO_BATCH}" != "1" || "${OPTIMIZER_OFFLOAD}" != "false" || "${FSDP_OFFLOAD_POLICY}" != "true" ]]; then
        echo "ERROR: st-pilot keeps the fixed FSDP2 memory and eight-DCU deployment" >&2
        exit 2
    fi
fi
if [[ "${PLAN_ONLY}" != "0" && "${PLAN_ONLY}" != "1" ]]; then
    echo "ERROR: PLAN_ONLY must be 0 or 1" >&2
    exit 2
fi
if [[ "${PLAN_ONLY}" == "1" && "${PRECHECK_ONLY}" == "1" ]]; then
    echo "ERROR: PLAN_ONLY and PRECHECK_ONLY are mutually exclusive" >&2
    exit 2
fi
if [[ "${PRECHECK_ONLY}" != "0" && "${PRECHECK_ONLY}" != "1" ]]; then
    echo "ERROR: PRECHECK_ONLY must be 0 or 1" >&2
    exit 2
fi
case "${REWARD_ARM}" in
    "")
        if [[ -n "${REWARD_TAU}" ]]; then
            echo "ERROR: REWARD_TAU requires REWARD_ARM=b" >&2
            exit 2
        fi
        ;;
    a)
        if [[ -n "${REWARD_TAU}" ]]; then
            echo "ERROR: REWARD_TAU only applies to REWARD_ARM=b" >&2
            exit 2
        fi
        ;;
    b) ;;
    *)
        echo "ERROR: REWARD_ARM must be a or b, got '${REWARD_ARM}'" >&2
        exit 2
        ;;
esac
REWARD_SHAPE=""
if [[ "${REWARD_ARM}" == "a" ]]; then
    REWARD_SHAPE=paper
fi
if [[ "${REWARD_ARM}" == "b" ]]; then
    REWARD_SHAPE=bimodal
    REWARD_TAU="${REWARD_TAU:-0.2}"
fi
# Arm runs compare their deployments across arm-specific run directories, so
# the records need one shared directory that is neither arm's RUN_DIR.
if [[ -n "${REWARD_ARM}" && -z "${ARM_RECORD_DIR}" ]]; then
    echo "ERROR: REWARD_ARM requires ARM_RECORD_DIR, a shared persistent directory for both arms' deployment records" >&2
    exit 2
fi
if [[ -z "${REWARD_ARM}" && -n "${ARM_RECORD_DIR}" ]]; then
    echo "ERROR: ARM_RECORD_DIR only applies with REWARD_ARM=a or b" >&2
    exit 2
fi
REWARD_ARGS=()
ARM_RECORD_ARGS=()
if [[ -n "${REWARD_ARM}" ]]; then
    REWARD_ARGS+=(--arm "${REWARD_ARM}")
    ARM_RECORD_ARGS+=(--reward-shape "${REWARD_SHAPE}")
    if [[ "${REWARD_ARM}" == "b" ]]; then
        REWARD_ARGS+=(--reward-tau "${REWARD_TAU}")
        ARM_RECORD_ARGS+=(--reward-tau "${REWARD_TAU}")
    fi
fi

# The rubric-rlcr-st arm is selected explicitly and never silently falls back
# to the old inference-only scoring segment. It cannot be combined with the
# bimodal reward shape or with asynchronous/deferred scoring.
case "${SCORING_ARM}" in
    "")
        ;;
    rubric-rlcr-st)
        if [[ -n "${REWARD_ARM}" ]]; then
            if [[ "${REWARD_ARM}" == "b" ]]; then
                echo "ERROR: rubric-rlcr-st cannot be combined with the bimodal reward shape (REWARD_ARM=b)" >&2
            else
                echo "ERROR: REWARD_ARM applies only to the existing rubric-rlcr arm; select rubric-rlcr-st with SCORING_ARM=rubric-rlcr-st" >&2
            fi
            exit 2
        fi
        if [[ -n "${CYGNUS_DEFERRED_SCORING:-}" && "${CYGNUS_DEFERRED_SCORING}" != "0" ]]; then
            echo "ERROR: rubric-rlcr-st requires synchronous scoring training; deferred scoring is not supported" >&2
            exit 2
        fi
        if [[ "${SEGMENT_LOSS_MODE}" != "joint_token_mean" ]]; then
            echo "ERROR: rubric-rlcr-st fixes the segment loss mode at joint_token_mean, got '${SEGMENT_LOSS_MODE}'" >&2
            exit 2
        fi
        ;;
    *)
        echo "ERROR: SCORING_ARM must be rubric-rlcr-st, got '${SCORING_ARM}'" >&2
        exit 2
        ;;
esac
RUBRIC_VERSION=""
SCORING_PROMPT_HASH=""
SCORING_TEMPERATURE=""
SCORING_TOP_P=""
SCORING_LOSS_WEIGHT=""
if [[ "${SCORING_ARM}" == "rubric-rlcr-st" ]]; then
    # Read the provenance from the versioned rubric in code, never from an
    # ambient environment that could carry a stale hash or version.
    if ! SCORING_PROVENANCE=$(env \
        -u CYGNUS_SCORING_ARM \
        -u CYGNUS_RUBRIC_VERSION \
        -u CYGNUS_SCORING_PROMPT_HASH \
        -u CYGNUS_SCORING_TEMPERATURE \
        -u CYGNUS_SCORING_TOP_P \
        -u CYGNUS_SCORING_LOSS_WEIGHT \
        -u CYGNUS_TRAINER_MODE \
        PYTHONPATH="${REPO_ROOT}" \
        CYGNUS_SCORING_ARM="${SCORING_ARM}" \
        CYGNUS_REWARD_SHAPE=paper \
        CYGNUS_CONFIDENCE_SOURCE="${CONFIDENCE_SOURCE}" \
        CYGNUS_DEFERRED_SCORING="" \
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/scoring_arm_provenance.py"); then
        echo "ERROR: rubric-rlcr-st provenance validation failed" >&2
        exit 2
    fi
    RUBRIC_VERSION=$(printf '%s\n' "${SCORING_PROVENANCE}" | sed -n 's/^rubric_version=//p')
    SCORING_PROMPT_HASH=$(printf '%s\n' "${SCORING_PROVENANCE}" | sed -n 's/^prompt_hash=//p')
    SCORING_TEMPERATURE=$(printf '%s\n' "${SCORING_PROVENANCE}" | sed -n 's/^scoring_temperature=//p')
    SCORING_TOP_P=$(printf '%s\n' "${SCORING_PROVENANCE}" | sed -n 's/^scoring_top_p=//p')
    SCORING_LOSS_WEIGHT=$(printf '%s\n' "${SCORING_PROVENANCE}" | sed -n 's/^scoring_loss_weight=//p')
    if [[ -z "${RUBRIC_VERSION}" || -z "${SCORING_PROMPT_HASH}" ]]; then
        echo "ERROR: rubric-rlcr-st provenance is missing the rubric version or prompt hash" >&2
        exit 2
    fi
fi

RECIPE_MODE_ARGS=()
if [[ "${REQUIRE_FULL_MATH}" == "1" ]]; then
    RECIPE_MODE_ARGS+=(--require-full-math)
fi

render_recipe_overrides() {
    RECIPE_OVERRIDES="${RUN_DIR}/recipe_overrides.txt"
    if [[ ! -f "${RECIPE_OVERRIDES}" || -n "${REWARD_ARM}" ]]; then
        # An arm renders its shape override into the cached file, so a reused
        # run directory must prove the cache belongs to this arm and tau; the
        # render is deterministic for the same recipe and arm.
        RECIPE_RENDER="${RUN_DIR}/recipe_overrides.rendered"
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/render_verl_recipe.py" "${RECIPE_PATH}" "${RECIPE_MODE_ARGS[@]}" "${REWARD_ARGS[@]}" > "${RECIPE_RENDER}"
        if [[ ! -f "${RECIPE_OVERRIDES}" ]]; then
            mv "${RECIPE_RENDER}" "${RECIPE_OVERRIDES}"
        elif [[ -n "${REWARD_ARM}" ]] && ! cmp -s "${RECIPE_RENDER}" "${RECIPE_OVERRIDES}"; then
            rm -f "${RECIPE_RENDER}"
            echo "ERROR: ${RECIPE_OVERRIDES} does not match this arm's render (REWARD_ARM=${REWARD_ARM}); the run directory belongs to another arm or tau, use a new RUN_NAME" >&2
            exit 2
        else
            rm -f "${RECIPE_RENDER}"
        fi
    fi
}

record_arm_deployment() {
    if [[ -n "${REWARD_ARM}" ]]; then
        if ! PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" \
            "${REPO_ROOT}/scripts/check_arm_symmetry.py" record \
            --arm "${REWARD_ARM}" \
            --recipe "${RECIPE_PATH}" \
            --model-path "${MODEL_PATH}" \
            --data-dir "${DATA_DIR}" \
            --rollout-n "${ROLLOUT_N}" \
            --record-dir "${ARM_RECORD_DIR}" \
            "${ARM_RECORD_ARGS[@]}"; then
            echo "ERROR: arm deployment precheck failed; refusing to launch" >&2
            exit 2
        fi
    fi
}

export_reward_shape() {
    if [[ -n "${REWARD_ARM}" ]]; then
        export CYGNUS_REWARD_SHAPE="${REWARD_SHAPE}"
        if [[ "${REWARD_ARM}" == "b" ]]; then
            export CYGNUS_REWARD_TAU="${REWARD_TAU}"
        else
            unset CYGNUS_REWARD_TAU
        fi
    else
        # The default single run pins the paper shape. An ambient
        # CYGNUS_REWARD_SHAPE would otherwise switch this run to the bimodal
        # shape while env.txt and launch_env.txt record an empty value.
        export CYGNUS_REWARD_SHAPE=paper
        unset CYGNUS_REWARD_TAU
    fi
}

SEQUENCES_PER_STEP=$((TRAIN_BATCH * ROLLOUT_N))
if (( SEQUENCES_PER_STEP < 8 || SEQUENCES_PER_STEP % 8 != 0 )); then
    echo "ERROR: TRAIN_BATCH * ROLLOUT_N = ${SEQUENCES_PER_STEP}; verl requires a positive multiple of the 8 GPUs" >&2
    exit 1
fi

RUN_DIR="${RUN_ROOT}"
CKPT_DIR="${CYGNUS_CKPT_ROOT}/${RUN_NAME}/checkpoints"
HEALTH_OUTPUT_DIR="${RUN_DIR}"
DIAG_DIR="${RUN_DIR}/reward_diagnostics"

if [[ "${PLAN_ONLY}" != "1" ]]; then
SAFE_PATHS=("${MODEL_PATH}" "${DATA_DIR}" "${CKPT_ROOT}" "${RUN_ROOT}" "${HEALTH_SLICE_PATH}" "${HEALTH_OUTPUT_DIR}")
if [[ -n "${ARM_RECORD_DIR}" ]]; then
    SAFE_PATHS+=("${ARM_RECORD_DIR}")
fi
for SAFE_PATH in "${SAFE_PATHS[@]}"; do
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
if [[ ! -r "${HEALTH_SLICE_PATH}" ]]; then
    echo "ERROR: health slice is not readable: ${HEALTH_SLICE_PATH}" >&2
    exit 2
fi
if [[ ! -d "${CKPT_ROOT}" || ! -w "${CKPT_ROOT}" ]]; then
    echo "ERROR: CKPT_ROOT must be an existing writable external mount: ${CKPT_ROOT}" >&2
    exit 2
fi
case "${RUN_ROOT}/" in
    "${CKPT_ROOT%/}/"*) ;;
    *) echo "ERROR: RUN_ROOT must be inside CKPT_ROOT" >&2; exit 2 ;;
esac
case "${HEALTH_OUTPUT_DIR}/" in
    "${CKPT_ROOT%/}/"*) ;;
    *) echo "ERROR: HEALTH_OUTPUT_DIR must be inside CKPT_ROOT" >&2; exit 2 ;;
esac
if [[ -n "${ARM_RECORD_DIR}" ]]; then
    case "${ARM_RECORD_DIR}/" in
        "${CKPT_ROOT%/}/"*) ;;
        *) echo "ERROR: ARM_RECORD_DIR must be inside CKPT_ROOT so both arms keep their records on the persistent volume" >&2; exit 2 ;;
    esac
fi
# ARM_RECORD_DIR is a child of CKPT_ROOT, whose dedicated mount is checked
# below; the record directory itself may not exist yet.
for MOUNT_PATH in "${MODEL_PATH}" "${DATA_DIR}" "${CKPT_ROOT}" "${HEALTH_SLICE_PATH}"; do
    if ! MOUNT_TARGET=$(findmnt -T "${MOUNT_PATH}" -n -o TARGET); then
        echo "ERROR: cannot identify the filesystem mount for ${MOUNT_PATH}" >&2
        exit 2
    fi
    MOUNT_FSTYPE=$(findmnt -T "${MOUNT_PATH}" -n -o FSTYPE)
    if [[ -z "${MOUNT_TARGET}" || "${MOUNT_TARGET}" == "/" || "${MOUNT_FSTYPE}" == "overlay" ]]; then
        echo "ERROR: path is not on a dedicated external mount: ${MOUNT_PATH} (${MOUNT_TARGET}, ${MOUNT_FSTYPE})" >&2
        exit 2
    fi
done
if [[ ! -r "${RECIPE_PATH}" || ! -r "${AGENT_LOOP_CONFIG}" ]]; then
    echo "ERROR: recipe or agent-loop config is not readable" >&2
    exit 2
fi
if [[ ! -d "${VERL_DAS_ROOT}/third_party/verl/verl" ]]; then
    echo "ERROR: pinned verl-das base is missing: ${VERL_DAS_ROOT}" >&2
    exit 2
fi
if ! git -C "${REPO_ROOT}" rev-parse HEAD >/dev/null 2>&1; then
    echo "ERROR: source deployment has no Git revision: ${REPO_ROOT}" >&2
    exit 2
fi
source "${REPO_ROOT}/scripts/source_revision.sh"
SOURCE_REVISION=$(git -C "${REPO_ROOT}" rev-parse --short HEAD)
CYGNUS_SOURCE_REVISION=$(source_revision "${REPO_ROOT}")
export CYGNUS_SOURCE_REVISION
if [[ "${PRECHECK_ONLY}" != "1" && "${PLAN_ONLY}" != "1" && "${CYGNUS_SOURCE_REVISION}" != "${SOURCE_REVISION}" ]]; then
    echo "ERROR: real training requires a clean Git deployment at a fixed revision; commit and deploy the source before launching ${EXPERIMENT_MODE}" >&2
    exit 2
fi
if [[ "${RUN_SHA}" != "${SOURCE_REVISION}" ]]; then
    if [[ -z "${RUN_SHA+x}" ]]; then
        RUN_SHA="${SOURCE_REVISION}"
        RUN_NAME="rubric-rlcr-$(date +%Y%m%d-%H%M%S)-${RUN_SHA}"
        RUN_ROOT="${CYGNUS_CKPT_ROOT}/${RUN_NAME}/runs"
    else
        echo "ERROR: RUN_SHA must match the deployed source revision" >&2
        exit 2
    fi
fi
if ! git -C "${VERL_DAS_ROOT}" rev-parse HEAD >/dev/null 2>&1; then
    echo "ERROR: verl-das deployment has no Git revision: ${VERL_DAS_ROOT}" >&2
    exit 2
fi
if ! source /opt/dtk/env.sh 2>/dev/null; then
    echo "ERROR: cannot source /opt/dtk/env.sh" >&2
    exit 2
fi
if [[ ! -d "${CYGNUS_PYTHON_PACKAGES}" ]]; then
    echo "ERROR: verified project Python package directory is missing: ${CYGNUS_PYTHON_PACKAGES}" >&2
    exit 2
fi
ST_MODULE_IMPORT=":"
if [[ "${SCORING_ARM}" == "rubric-rlcr-st" ]]; then
    ST_MODULE_IMPORT="import cygnus.adapters.scoring_training_loop"
fi
if ! /usr/bin/python3 -c "import torch, vllm, ray; import cygnus.adapters.verl_reward; ${ST_MODULE_IMPORT}"; then
    echo "ERROR: the frozen PYTHONPATH cannot import the training stack and selected Cygnus adapters" >&2
    exit 2
fi
if ! /usr/bin/python3 -c 'import torch; raise SystemExit(torch.cuda.device_count() != 8)' >/dev/null 2>&1; then
    echo "ERROR: T10 requires all 8 GPUs" >&2
    exit 2
fi
if ! PYTHONPATH="${REPO_ROOT}" /usr/bin/python3     "${REPO_ROOT}/scripts/render_verl_recipe.py" "${RECIPE_PATH}"     --require-full-math "${REWARD_ARGS[@]}" >/dev/null; then
    echo "ERROR: recipe does not match the complete Math contract" >&2
    exit 2
fi
if ! VERL_DAS_ROOT="${VERL_DAS_ROOT}" CHECK_ONLY=1 bash "${REPO_ROOT}/scripts/apply_dcu_patches.sh"; then
    echo "ERROR: verl-das must be pristine or contain exactly the audited patches" >&2
    exit 2
fi
PATCH_STATE_CHECKED=1
if ! /usr/bin/python3 - <<'PLATFORM_CHECK'
import importlib.metadata as md
from vllm.platforms import current_platform
from vllm.plugins import load_plugins_by_group

print(f"vllm_platform={type(current_platform).__module__}.{type(current_platform).__name__}")
for group in ("vllm.platform_plugins", "vllm.general_plugins"):
    entries = tuple(md.entry_points(group=group))
    for entry in entries:
        print(f"entry_point {group} {entry.name}={entry.value}")
    selected = load_plugins_by_group(group)
    print(f"selected_plugins {group}={sorted(selected)}")
    if selected:
        raise SystemExit(f"VLLM_PLUGINS must select no plugins; {group} selected {sorted(selected)}")
PLATFORM_CHECK
then
    echo "ERROR: cannot verify the built-in rollout platform and empty plugin selection" >&2
    exit 2
fi
fi
export CYGNUS_HEALTH_ATTEMPT_ID="${RUN_SHA}-$(date +%Y%m%d-%H%M%S)-$$"
if [[ "${PRECHECK_ONLY}" == "1" ]]; then
    /usr/bin/python3 -c 'import os; from vllm.platforms import current_platform; print("PRECHECK PLATFORM: {}.{}; VLLM_PLUGINS={!r}".format(type(current_platform).__module__, type(current_platform).__name__, os.environ["VLLM_PLUGINS"]))'
    echo "PRECHECK OK: mode=${EXPERIMENT_MODE}, required Math recipe, external paths, volumes, source revisions and 8 GPUs"
    echo "PRECHECK PILOT: st_pilot=${ST_PILOT} gradient_pilot=${ST_GRADIENT_PILOT}"
    echo "PRECHECK NOTE: GPU exclusivity must be confirmed by the run coordinator"
    exit 0
fi

if [[ "${PLAN_ONLY}" == "1" ]]; then
    case "${RUN_ROOT}/" in
        "${CKPT_ROOT%/}/"*) ;;
        *) echo "ERROR: RUN_ROOT must be inside CKPT_ROOT" >&2; exit 2 ;;
    esac
    if [[ -n "${ARM_RECORD_DIR}" ]]; then
        case "${ARM_RECORD_DIR}/" in
            "${CKPT_ROOT%/}/"*) ;;
            *) echo "ERROR: ARM_RECORD_DIR must be inside CKPT_ROOT so both arms keep their records on the persistent volume" >&2; exit 2 ;;
        esac
    fi
    mkdir -p "${RUN_DIR}"
    if [[ -n "${ARM_RECORD_DIR}" ]]; then
        mkdir -p "${ARM_RECORD_DIR}"
    fi
    render_recipe_overrides
    record_arm_deployment
    export_reward_shape
    ARM_RECORD_PATH=""
    if [[ -n "${REWARD_ARM}" ]]; then
        ARM_RECORD_PATH="${ARM_RECORD_DIR}/arm_deployment-${REWARD_ARM}.json"
    fi
    {
        echo "reward_arm=${REWARD_ARM}"
        echo "reward_shape=${CYGNUS_REWARD_SHAPE}"
        echo "reward_tau=${CYGNUS_REWARD_TAU-}"
        echo "recipe_overrides=${RECIPE_OVERRIDES}"
        echo "arm_record=${ARM_RECORD_PATH}"
        echo "record_dir=${ARM_RECORD_DIR}"
        echo "run_dir=${RUN_DIR}"
    } > "${RUN_DIR}/plan.txt"
    echo "PLAN OK: arm=${REWARD_ARM:-single} shape=${CYGNUS_REWARD_SHAPE} tau=${CYGNUS_REWARD_TAU-}"
    exit 0
fi



mkdir -p "${RUN_DIR}" "${CKPT_DIR}" "${DIAG_DIR}"
if [[ -n "${ARM_RECORD_DIR}" ]]; then
    mkdir -p "${ARM_RECORD_DIR}"
fi
# An old exit status belongs to the previous attempt, not this running launch.
rm -f "${RUN_DIR}/exit_code"
finish_run() {
    status=$?
    echo "${status}" > "${RUN_DIR}/exit_code"
    if [[ -f "${RUN_DIR}/launch_env.txt" ]]; then
        PYTHONPATH="${REPO_ROOT}" /usr/bin/python3 \
            "${REPO_ROOT}/scripts/report_rubric_rlcr_run.py" "${RUN_DIR}" || true
    fi
    exit "${status}"
}
trap finish_run EXIT

# Freeze the run name and repo root into the per-run copy once.
if [[ "${SCRIPT_PATH}" != "${RUN_DIR}/launch.sh" && ! -f "${RUN_DIR}/launch.sh" ]]; then
    cp "${SCRIPT_PATH}" "${RUN_DIR}/launch.sh"
    sed -i "s|^RUN_NAME=.*|RUN_NAME=\"${RUN_NAME}\"|" "${RUN_DIR}/launch.sh"
    sed -i "s|^REPO_ROOT=.*|REPO_ROOT=\"${REPO_ROOT}\"|" "${RUN_DIR}/launch.sh"
    sed -i "s|^EXPERIMENT_MODE=${EXPERIMENT_MODE:-full}$|EXPERIMENT_MODE=\"${EXPERIMENT_MODE}\"|" "${RUN_DIR}/launch.sh"
    if [[ "${EXPERIMENT_MODE}" == "st-pilot" ]]; then
        sed -i "s|^TOTAL_STEPS=.*|TOTAL_STEPS=\"${TOTAL_STEPS}\"|" "${RUN_DIR}/launch.sh"
        sed -i "s|^SAVE_FREQ=.*|SAVE_FREQ=\"${SAVE_FREQ}\"|" "${RUN_DIR}/launch.sh"
    fi
    # Pin the arm too, so resuming through the frozen script cannot drop it.
    if [[ -n "${REWARD_ARM}" ]]; then
        sed -i "s|^REWARD_ARM=.*|REWARD_ARM=\"${REWARD_ARM}\"|" "${RUN_DIR}/launch.sh"
        sed -i "s|^REWARD_TAU=.*|REWARD_TAU=\"${REWARD_TAU}\"|" "${RUN_DIR}/launch.sh"
        sed -i "s|^ARM_RECORD_DIR=.*|ARM_RECORD_DIR=\"${ARM_RECORD_DIR}\"|" "${RUN_DIR}/launch.sh"
    fi
    if [[ -n "${SCORING_ARM}" ]]; then
        sed -i "s|^SCORING_ARM=.*|SCORING_ARM=\"${SCORING_ARM}\"|" "${RUN_DIR}/launch.sh"
    fi
    sed -i "s|^AGENT_LOOP_MANAGER_CLASS=.*|AGENT_LOOP_MANAGER_CLASS=\"${AGENT_LOOP_MANAGER_CLASS}\"|" "${RUN_DIR}/launch.sh"
    chmod +x "${RUN_DIR}/launch.sh"
fi

# A resume must keep the arm it was frozen with: the frozen environment, the
# cached recipe overrides, and env.txt are never rewritten, so a launch that
# switched arms or tau would leave the driver and the reward workers on two
# different shapes.
if [[ -f "${RUN_DIR}/launch_env.txt" ]]; then
    for FROZEN_KEY in EXPERIMENT_MODE ST_PILOT; do
        FROZEN_VALUE=$(sed -n "s/^${FROZEN_KEY}=//p" "${RUN_DIR}/launch_env.txt" | head -n 1)
        if [[ "${FROZEN_VALUE}" != "${!FROZEN_KEY}" ]]; then
            echo "ERROR: this run directory was frozen with ${FROZEN_KEY}='${FROZEN_VALUE}'; use a new RUN_NAME for another experiment mode" >&2
            exit 2
        fi
    done
    for FROZEN_KEY in REWARD_ARM REWARD_SHAPE REWARD_TAU ARM_RECORD_DIR; do
        FROZEN_VALUE=$(sed -n "s/^${FROZEN_KEY}=//p" "${RUN_DIR}/launch_env.txt" | head -n 1)
        if [[ "${FROZEN_VALUE}" != "${!FROZEN_KEY}" ]]; then
            echo "ERROR: this run directory was frozen with ${FROZEN_KEY}='${FROZEN_VALUE}' but this launch sets '${!FROZEN_KEY}'; use a new RUN_NAME for another arm or tau" >&2
            exit 2
        fi
    done
    FROZEN_SCORING_ARM=$(sed -n "s/^SCORING_ARM=//p" "${RUN_DIR}/launch_env.txt" | head -n 1)
    if [[ "${FROZEN_SCORING_ARM}" != "${SCORING_ARM}" ]]; then
        echo "ERROR: this run directory was frozen with SCORING_ARM='${FROZEN_SCORING_ARM}' but this launch sets '${SCORING_ARM}'; use a new RUN_NAME for another arm" >&2
        exit 2
    fi
    # A run frozen before these keys were recorded keeps resuming; the full
    # mode check above already pins both values for this launch.
    FROZEN_MANAGER_CLASS=$(sed -n "s/^AGENT_LOOP_MANAGER_CLASS=//p" "${RUN_DIR}/launch_env.txt" | head -n 1)
    if [[ -n "${FROZEN_MANAGER_CLASS}" && "${FROZEN_MANAGER_CLASS}" != "${AGENT_LOOP_MANAGER_CLASS}" ]]; then
        echo "ERROR: this run directory was frozen with AGENT_LOOP_MANAGER_CLASS='${FROZEN_MANAGER_CLASS}' but this launch sets '${AGENT_LOOP_MANAGER_CLASS}'; use a new RUN_NAME for another arm" >&2
        exit 2
    fi
    FROZEN_MINI_BATCH=$(sed -n "s/^PPO_MINI_BATCH_SIZE=//p" "${RUN_DIR}/launch_env.txt" | head -n 1)
    if [[ -n "${FROZEN_MINI_BATCH}" && "${FROZEN_MINI_BATCH}" != "${PPO_MINI_BATCH_SIZE}" ]]; then
        echo "ERROR: this run directory was frozen with PPO_MINI_BATCH_SIZE='${FROZEN_MINI_BATCH}' but this launch sets '${PPO_MINI_BATCH_SIZE}'; use a new RUN_NAME for another arm" >&2
        exit 2
    fi
fi

# Record the effective environment once. A resume gets a new attempt id but
# must not rewrite the frozen launch record or its original source revision.
if [[ ! -f "${RUN_DIR}/launch_env.txt" ]]; then
cat > "${RUN_DIR}/launch_env.txt" <<EOF
EXPERIMENT_MODE=${EXPERIMENT_MODE}
PRECHECK_ONLY=0
ST_PILOT=${ST_PILOT}
ST_GRADIENT_PILOT=${ST_GRADIENT_PILOT}
CYGNUS_PYTHON_PACKAGES=${CYGNUS_PYTHON_PACKAGES}
VLLM_PLUGINS=${VLLM_PLUGINS}
REQUIRE_FULL_MATH=${REQUIRE_FULL_MATH}
RUN_NAME=${RUN_NAME}
RUN_SHA=${RUN_SHA}
PROJECT_ROOT=${PROJECT_ROOT}
VERL_DAS_ROOT=${VERL_DAS_ROOT}
MODEL_PATH=${MODEL_PATH}
DATA_DIR=${DATA_DIR}
CKPT_ROOT=${CKPT_ROOT}
CYGNUS_CKPT_ROOT=${CYGNUS_CKPT_ROOT}
RUN_ROOT=${RUN_ROOT}
ARM_RECORD_DIR=${ARM_RECORD_DIR}
RUN_DIR=${RUN_DIR}
CKPT_DIR=${CKPT_DIR}
DIAG_DIR=${DIAG_DIR}
RECIPE_PATH=${RECIPE_PATH}
AGENT_LOOP_CONFIG=${AGENT_LOOP_CONFIG}
DEFAULT_AGENT_LOOP=${DEFAULT_AGENT_LOOP}
AGENT_LOOP_MANAGER_CLASS=${AGENT_LOOP_MANAGER_CLASS}
CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE}
REWARD_ARM=${REWARD_ARM}
REWARD_SHAPE=${REWARD_SHAPE}
REWARD_TAU=${REWARD_TAU}
REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS}
GROUP_TIMEOUT_S=${GROUP_TIMEOUT_S}
TOTAL_STEPS=${TOTAL_STEPS}
SAVE_FREQ=${SAVE_FREQ}
RESUME_MODE=${RESUME_MODE}
TRAIN_BATCH=${TRAIN_BATCH}
ROLLOUT_N=${ROLLOUT_N}
MINI_BATCH=${MINI_BATCH}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE}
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
SCORING_ARM=${SCORING_ARM}
EOF
if [[ "${SCORING_ARM}" == "rubric-rlcr-st" ]]; then
cat >> "${RUN_DIR}/launch_env.txt" <<EOF
RUBRIC_VERSION=${RUBRIC_VERSION}
SCORING_PROMPT_HASH=${SCORING_PROMPT_HASH}
SCORING_TEMPERATURE=${SCORING_TEMPERATURE}
SCORING_TOP_P=${SCORING_TOP_P}
SCORING_LOSS_WEIGHT=${SCORING_LOSS_WEIGHT}
SEGMENT_LOSS_MODE=${SEGMENT_LOSS_MODE}
SEGMENT_LOSS_INTEGRATION=pilot_validation_required
EOF
fi
fi

# Tee everything to the run log while keeping the exit code.
if [[ "${RUBRIC_LOG_TEE:-1}" == "1" ]]; then
    export RUBRIC_LOG_TEE=0
    exec > >(tee -a "${RUN_DIR}/train.log") 2>&1
fi

export VLLM_PLUGINS=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CYGNUS_PYTHON_PACKAGES}:${REPO_ROOT}:${VERL_DAS_ROOT}:${VERL_DAS_ROOT}/third_party/verl${PYTHONPATH:+:${PYTHONPATH}}"
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export VLLM_CUDART_SO_PATH=/opt/dtk/hip/lib/libgalaxyhip.so
# The optional vllm-hcu plugin is built against a different 0.21 snapshot.
# The base DAS vLLM supplies the verified HCU platform for this run.
# The precheck selected no external platform or general plugins.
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
export CYGNUS_RUN_NAME="${RUN_NAME}"
# Keep the dirty suffix computed during precheck; do not replace it with RUN_SHA.
export CYGNUS_SOURCE_REVISION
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
# The explicit scoring-gradient arm and its provenance reach the AgentLoop and
# reward workers through the inherited environment and the rendered Ray env.
if [[ "${SCORING_ARM}" == "rubric-rlcr-st" ]]; then
    export CYGNUS_SCORING_ARM="${SCORING_ARM}"
    export CYGNUS_RUBRIC_VERSION="${RUBRIC_VERSION}"
    export CYGNUS_SCORING_PROMPT_HASH="${SCORING_PROMPT_HASH}"
    export CYGNUS_SCORING_TEMPERATURE="${SCORING_TEMPERATURE}"
    export CYGNUS_SCORING_TOP_P="${SCORING_TOP_P}"
    export CYGNUS_SCORING_LOSS_WEIGHT="${SCORING_LOSS_WEIGHT}"
    export CYGNUS_SEGMENT_LOSS_MODE="${SEGMENT_LOSS_MODE}"
    export CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR="${DIAG_DIR}"
fi
# The full arm exports 0 above; only the isolated one-step ST pilot exports 1.
export CYGNUS_ST_GRADIENT_PILOT
# The shape (and, for the bimodal arm, its tau) must reach the reward workers.
# The training process inherits these exports, and the rendered arm recipe also
# carries them through ray_kwargs.ray_init.runtime_env.env_vars so remote actors
# see the same values. Arm a must not carry a tau at all.
if [[ -n "${REWARD_ARM}" ]]; then
    export CYGNUS_REWARD_SHAPE="${REWARD_SHAPE}"
    if [[ "${REWARD_ARM}" == "b" ]]; then
        export CYGNUS_REWARD_TAU="${REWARD_TAU}"
    else
        unset CYGNUS_REWARD_TAU
    fi
else
    # The default single run pins the paper shape. An ambient
    # CYGNUS_REWARD_SHAPE would otherwise switch this run to the bimodal shape
    # while env.txt and launch_env.txt record an empty value.
    export CYGNUS_REWARD_SHAPE=paper
    unset CYGNUS_REWARD_TAU
fi
export VERL_FILE_LOGGER_PATH="${RUN_DIR}/metrics.jsonl"
export TENSORBOARD_DIR="${RUN_DIR}/tensorboard"
# Do not export HIP_VISIBLE_DEVICES: Ray assigns one card per actor.

if [[ ! -f "${RUN_DIR}/env.txt" ]]; then
{
    echo "run_name=${RUN_NAME}"
    echo "run_sha=${RUN_SHA}"
    echo "experiment_mode=${EXPERIMENT_MODE} st_pilot=${ST_PILOT} gradient_pilot=${ST_GRADIENT_PILOT}"
    echo "date=$(date -Is)"
    echo "model_path=${MODEL_PATH}"
    echo "data_dir=${DATA_DIR}"
    echo "recipe=${RECIPE_PATH}"
    echo "python_packages=${CYGNUS_PYTHON_PACKAGES}"
    echo "agent_loop_config=${AGENT_LOOP_CONFIG}"
    echo "default_agent_loop=${DEFAULT_AGENT_LOOP}"
    echo "confidence_source=${CONFIDENCE_SOURCE} reward_num_workers=${REWARD_NUM_WORKERS} group_timeout_s=${GROUP_TIMEOUT_S}"
    # The default single run pins the paper shape even though REWARD_SHAPE is
    # empty, so env.txt records the effective shape.
    echo "reward_arm=${REWARD_ARM} reward_shape=${REWARD_SHAPE:-paper} reward_tau=${REWARD_TAU}"
    if [[ "${SCORING_ARM}" == "rubric-rlcr-st" ]]; then
        echo "scoring_arm=${SCORING_ARM} rubric_version=${RUBRIC_VERSION} scoring_prompt_hash=${SCORING_PROMPT_HASH} scoring_temperature=${SCORING_TEMPERATURE} scoring_top_p=${SCORING_TOP_P} scoring_loss_weight=${SCORING_LOSS_WEIGHT} segment_loss_mode=${SEGMENT_LOSS_MODE} segment_loss_integration=pilot_validation_required agent_loop_manager=${AGENT_LOOP_MANAGER_CLASS} ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
    fi
    echo "health_enabled=${HEALTH_ENABLED} health_interval=${HEALTH_INTERVAL} health_slice_size=${HEALTH_SLICE_SIZE} health_k=${HEALTH_ROLLOUTS_PER_QUESTION} health_concurrency=${HEALTH_CONCURRENCY}"
    echo "health_slice=${HEALTH_SLICE_PATH} health_output=${HEALTH_OUTPUT_DIR}"
    echo "health_solve_max_tokens=${HEALTH_SOLVE_MAX_TOKENS} health_scoring_max_tokens=${HEALTH_SCORING_MAX_TOKENS} health_reask_max_tokens=${HEALTH_REASK_MAX_TOKENS} health_seed=${HEALTH_SEED} health_temperature=${HEALTH_TEMPERATURE}"
    echo "train_batch=${TRAIN_BATCH} rollout_n=${ROLLOUT_N} mini_batch=${MINI_BATCH} micro_batch=${MICRO_BATCH} sequences_per_step=${SEQUENCES_PER_STEP}"
    echo "max_prompt_len=${MAX_PROMPT_LEN} max_response_len=${MAX_RESPONSE_LEN} max_model_len=${MAX_MODEL_LEN}"
    echo "total_steps=${TOTAL_STEPS} save_freq=${SAVE_FREQ}"
    echo "tensor_parallel=${TENSOR_PARALLEL} gpu_mem_util=${GPU_MEM_UTIL} optimizer_offload=${OPTIMIZER_OFFLOAD} fsdp_offload_policy=${FSDP_OFFLOAD_POLICY}"
    echo "pytorch_alloc_conf=${PYTORCH_ALLOC_CONF}"
    echo "vllm_plugins=${VLLM_PLUGINS}"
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
fi

# Render the recipe before touching Ray, so a bad recipe aborts early.
render_recipe_overrides
mapfile -t RECIPE_ARGS < "${RECIPE_OVERRIDES}"
if [[ ! -f "${RECIPE_OVERRIDES}" || -n "${REWARD_ARM}" ]]; then
    # An arm renders its shape override into the cached file, so a reused run
    # directory must prove the cache belongs to this arm and tau; the render is
    # deterministic for the same recipe and arm.
    RECIPE_RENDER="${RUN_DIR}/recipe_overrides.rendered"
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/render_verl_recipe.py" "${RECIPE_PATH}" "${RECIPE_MODE_ARGS[@]}" "${REWARD_ARGS[@]}" > "${RECIPE_RENDER}"
    if [[ ! -f "${RECIPE_OVERRIDES}" ]]; then
        mv "${RECIPE_RENDER}" "${RECIPE_OVERRIDES}"
    elif [[ -n "${REWARD_ARM}" ]] && ! cmp -s "${RECIPE_RENDER}" "${RECIPE_OVERRIDES}"; then
        rm -f "${RECIPE_RENDER}"
        echo "ERROR: ${RECIPE_OVERRIDES} does not match this arm's render (REWARD_ARM=${REWARD_ARM}); the run directory belongs to another arm or tau, use a new RUN_NAME" >&2
        exit 2
    else
        rm -f "${RECIPE_RENDER}"
    fi
fi
mapfile -t RECIPE_ARGS < "${RECIPE_OVERRIDES}"

# Before any cluster work, record this arm's deployment in the shared record
# directory and, when the sibling arm has already recorded its own, prove the
# two share every deployment quantity. The arms have distinct run directories,
# so the records live in ARM_RECORD_DIR instead. On the first arm's launch the
# sibling file does not exist yet: comparing against a guessed deployment
# would prove nothing, so only this arm's record (recipe + launcher inputs) is
# validated and the cross-arm comparison is deferred until the sibling writes
# its file.
record_arm_deployment

if [[ "${PATCH_STATE_CHECKED}" == "1" ]]; then
    VERL_DAS_ROOT="${VERL_DAS_ROOT}" bash "${REPO_ROOT}/scripts/apply_dcu_patches.sh"
fi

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

# The st arm's provenance must reach remote Ray actors as well as the driver.
SCORING_ENV_ARGS=()
if [[ "${SCORING_ARM}" == "rubric-rlcr-st" ]]; then
    SCORING_ENV_ARGS+=(
        "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_SCORING_ARM=\"${SCORING_ARM}\""
        "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_RUBRIC_VERSION=\"${RUBRIC_VERSION}\""
        "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_SCORING_PROMPT_HASH=\"${SCORING_PROMPT_HASH}\""
        "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_SCORING_TEMPERATURE=\"${SCORING_TEMPERATURE}\""
        "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_SCORING_TOP_P=\"${SCORING_TOP_P}\""
        "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_SCORING_LOSS_WEIGHT=\"${SCORING_LOSS_WEIGHT}\""
        "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_SEGMENT_LOSS_MODE=\"${SEGMENT_LOSS_MODE}\""
        "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR=\"${DIAG_DIR}\""
        "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_ST_GRADIENT_PILOT=\"${CYGNUS_ST_GRADIENT_PILOT}\""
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
    "${SCORING_ENV_ARGS[@]}" \
    data.train_files="${DATA_DIR}/train.parquet" \
    data.val_files="${DATA_DIR}/test.parquet" \
    data.train_batch_size="${TRAIN_BATCH}" \
    data.max_prompt_length="${MAX_PROMPT_LEN}" \
    data.max_response_length="${MAX_RESPONSE_LEN}" \
    data.dataloader_num_workers=0 \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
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
    +actor_rollout_ref.rollout.agent.agent_loop_manager_class="${AGENT_LOOP_MANAGER_CLASS}" \
    reward.num_workers="${REWARD_NUM_WORKERS}" \
    reward.reward_manager.source=importlib \
    reward.reward_manager.name=VerlRewardManager \
    reward.reward_manager.module.path="${REPO_ROOT}/cygnus/adapters/verl_reward.py" \
    trainer.critic_warmup=0 \
    trainer.logger=[console,file] \
    trainer.project_name=cygnus-rubric-rlcr \
    trainer.experiment_name="${RUN_NAME}" \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=8 \
    trainer.device=cuda \
    trainer.total_training_steps="${TOTAL_STEPS}" \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.max_actor_ckpt_to_keep=1000 \
    trainer.resume_mode="${RESUME_MODE}" \
    trainer.del_local_ckpt_after_load=False \
    trainer.default_local_dir="${CKPT_DIR}" \
    +ray_kwargs.ray_init.num_gpus=8 \
    +ray_kwargs.ray_init.runtime_env.env_vars.TRITON_HIP_CLANG_PATH=/opt/dtk/aillvm/bin/clang \
    +ray_kwargs.ray_init.runtime_env.env_vars.TRITON_HIP_LLD_PATH=/opt/dtk/aillvm/bin/ld.lld \
    +ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CUDART_SO_PATH=/opt/dtk/hip/lib/libgalaxyhip.so \
    +ray_kwargs.ray_init.runtime_env.env_vars.VLLM_PLUGINS=\"${VLLM_PLUGINS}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="${PYTHONPATH}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_CONFIDENCE_SOURCE="${CONFIDENCE_SOURCE}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_ROLLOUT_N=\"${ROLLOUT_N}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_GROUP_TIMEOUT_S=\"${GROUP_TIMEOUT_S}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_DIAGNOSTICS_DIR="${DIAG_DIR}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_RUN_NAME=\"${RUN_NAME}\" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_SOURCE_REVISION="${CYGNUS_SOURCE_REVISION}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_ATTEMPT_ID="${CYGNUS_HEALTH_ATTEMPT_ID}" \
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

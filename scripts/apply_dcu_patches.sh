#!/usr/bin/env bash
# Apply the audited DCU and framework patches to the pinned verl-das tree.
#
# The base tree is expected to contain exactly these changes afterwards:
#   third_party/verl:          M verl/__init__.py
#                              M verl/experimental/agent_loop/single_turn_agent_loop.py
#                              M verl/trainer/ppo/rollout_corr_helper.py
#                              M verl/trainer/ppo/v1/agent_loop_tq.py
#                              M verl/trainer/ppo/v1/trainer_base.py
#                              M verl/utils/config.py
#                              M verl/utils/torch_functional.py
#                              M verl/utils/vllm/rocm_vllm_moe_expert_map.py
#                              M verl/workers/config/optimizer.py
#                              M verl/workers/engine/fsdp/transformer_impl.py
#                              M verl/workers/rollout/vllm_rollout/vllm_async_server.py
#                              M verl/workers/utils/losses.py
#   verl-das root:             M hcu_verl/adaptor/verl_adaptor.py
#                              (plus the dirty submodule marker for third_party/verl)
set -eo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
VERL_DAS_ROOT=${VERL_DAS_ROOT:-/openbayes/home/cygnus/src/third_party/verl-das}
VERL_SUBMODULE="${VERL_DAS_ROOT}/third_party/verl"
PATCH_DIR="${REPO_ROOT}/patches/dcu"
PATCH_DIR_VERL="${REPO_ROOT}/patches/verl"
CHECK_ONLY=${CHECK_ONLY:-0}
export PYTHONDONTWRITEBYTECODE=1

if [[ ! -d "${VERL_SUBMODULE}" ]]; then
    echo "ERROR: verl submodule not found at ${VERL_SUBMODULE}" >&2
    exit 1
fi

sub_state="pristine"
root_state="pristine"

inspect_patches() {
    local repository=$1
    local state_name=$2
    shift 2
    local patch
    local state="pristine"
    for patch in "$@"; do
        if git -C "${repository}" apply --reverse --check "${patch}" >/dev/null 2>&1; then
            state="patched"
        elif ! git -C "${repository}" apply --check "${patch}" >/dev/null 2>&1; then
            echo "ERROR: patch is partially applied or conflicts with local changes: ${patch}" >&2
            exit 1
        fi
    done
    printf -v "${state_name}" '%s' "${state}"
}

sub_patches=(
    "${PATCH_DIR}/0001-hcu-init.patch"
    "${PATCH_DIR}/0003-vllm-moe-expert-map-guard.patch"
    "${PATCH_DIR_VERL}/0004-linear-lr-scheduler.patch"
    "${PATCH_DIR_VERL}/0005-truncated-rollout-mask.patch"
    "${PATCH_DIR_VERL}/0006-rollout-corr-distribution.patch"
    "${PATCH_DIR_VERL}/0007-segment-token-mean-loss.patch"
    "${PATCH_DIR_VERL}/0008-dual-segment-tq-rollout.patch"
    "${PATCH_DIR_VERL}/0009-st-expanded-batch-validation.patch"
)
root_patches=("${PATCH_DIR}/0002-hcu-adaptor-optional-megatron.patch")
inspect_patches "${VERL_SUBMODULE}" sub_state "${sub_patches[@]}"
inspect_patches "${VERL_DAS_ROOT}" root_state "${root_patches[@]}"
if [[ "${sub_state}" != "${root_state}" ]]; then
    echo "ERROR: verl-das and third_party/verl must both be pristine or fully patched" >&2
    exit 1
fi

if [[ "${sub_state}" == "patched" ]]; then
    expected_sub=$(mktemp "${TMPDIR:-/tmp}/cygnus-verl-audit.XXXXXX")
    expected_root=$(mktemp "${TMPDIR:-/tmp}/cygnus-das-audit.XXXXXX")
    audit_index=$(mktemp "${TMPDIR:-/tmp}/cygnus-patch-index.XXXXXX")
    trap 'rm -f "${expected_sub}" "${expected_root}" "${audit_index}"' EXIT
    rm -f "${audit_index}"

    # Apply to temporary indexes, never to either deployment work tree. An
    # exact diff comparison catches extra edits inside an already patched file.
    GIT_INDEX_FILE="${audit_index}" git -C "${VERL_SUBMODULE}" read-tree HEAD
    for patch in "${sub_patches[@]}"; do
        GIT_INDEX_FILE="${audit_index}" git -C "${VERL_SUBMODULE}" apply --cached "${patch}"
    done
    GIT_INDEX_FILE="${audit_index}" git -C "${VERL_SUBMODULE}" diff --binary --cached > "${expected_sub}"
    rm -f "${audit_index}"
    GIT_INDEX_FILE="${audit_index}" git -C "${VERL_DAS_ROOT}" read-tree HEAD
    for patch in "${root_patches[@]}"; do
        GIT_INDEX_FILE="${audit_index}" git -C "${VERL_DAS_ROOT}" apply --cached "${patch}"
    done
    GIT_INDEX_FILE="${audit_index}" git -C "${VERL_DAS_ROOT}" diff --binary --cached > "${expected_root}"
    if ! git -C "${VERL_SUBMODULE}" diff --binary HEAD | cmp -s "${expected_sub}" -; then
        echo "ERROR: third_party/verl differs from the exact audited patch state" >&2
        exit 1
    fi
    if ! git -C "${VERL_DAS_ROOT}" diff --binary HEAD -- hcu_verl/adaptor/verl_adaptor.py | cmp -s "${expected_root}" -; then
        echo "ERROR: verl-das adaptor differs from the exact audited patch state" >&2
        exit 1
    fi
elif [[ "${CHECK_ONLY}" != "1" && "${sub_state}" == "pristine" ]]; then
    for patch in "${sub_patches[@]}"; do
        git -C "${VERL_SUBMODULE}" apply "${patch}"
    done
    git -C "${VERL_DAS_ROOT}" apply "${root_patches[@]}"
    echo "applied all audited patches"
    sub_state="patched"
fi

sub_status=$(git -C "${VERL_SUBMODULE}" status --porcelain)
root_status=$(git -C "${VERL_DAS_ROOT}" status --porcelain)
if [[ "${sub_state}" == "pristine" ]]; then
    if [[ -n "${sub_status}" ]]; then
        echo "ERROR: pristine third_party/verl contains unreviewed changes:" >&2
        echo "${sub_status}" >&2
        exit 1
    fi
    unexpected=$(printf '%s\n' "${root_status}" | grep -v -E '^ m third_party/verl$' || true)
else
    if [[ -n "$(git -C "${VERL_SUBMODULE}" ls-files --others --exclude-standard)" ]]; then
        echo "ERROR: unexpected untracked files in patched third_party/verl" >&2
        exit 1
    fi
    unexpected=$(printf '%s\n' "${root_status}" | grep -v -E '^( M|m ) (hcu_verl/adaptor/verl_adaptor\.py|third_party/verl)$' || true)
fi
if [[ -n "${unexpected}" ]]; then
    echo "ERROR: unexpected changes in verl-das:" >&2
    echo "${unexpected}" >&2
    exit 1
fi

if [[ "${sub_state}" == "pristine" ]]; then
    echo "OK: pristine base accepts every audited patch"
else
    echo "OK: base tree contains only the expected DCU and framework patches"
fi
git -C "${VERL_DAS_ROOT}" status --short

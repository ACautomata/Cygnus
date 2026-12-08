#!/usr/bin/env bash
# Apply the audited DCU and framework patches to the pinned verl-das tree.
#
# The base tree is expected to contain exactly these changes afterwards:
#   third_party/verl:          M verl/__init__.py
#                              M verl/experimental/agent_loop/single_turn_agent_loop.py
#                              M verl/trainer/ppo/rollout_corr_helper.py
#                              M verl/utils/torch_functional.py
#                              M verl/utils/vllm/rocm_vllm_moe_expert_map.py
#                              M verl/workers/config/optimizer.py
#                              M verl/workers/engine/fsdp/transformer_impl.py
#                              M verl/workers/rollout/vllm_rollout/vllm_async_server.py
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

apply_one() {
    local repo=$1
    local patch=$2
    if git -C "${repo}" apply --reverse --check "${patch}" >/dev/null 2>&1; then
        echo "already applied: ${patch}"
    elif [[ "${CHECK_ONLY}" == "1" ]]; then
        echo "ERROR: audited patch is not applied: ${patch}" >&2
        exit 1
    elif git -C "${repo}" apply --check "${patch}" >/dev/null 2>&1; then
        git -C "${repo}" apply "${patch}"
        echo "applied: ${patch}"
    else
        echo "ERROR: patch does not apply cleanly: ${patch}" >&2
        exit 1
    fi
}

apply_one "${VERL_SUBMODULE}" "${PATCH_DIR}/0001-hcu-init.patch"
apply_one "${VERL_SUBMODULE}" "${PATCH_DIR}/0003-vllm-moe-expert-map-guard.patch"
apply_one "${VERL_DAS_ROOT}" "${PATCH_DIR}/0002-hcu-adaptor-optional-megatron.patch"
apply_one "${VERL_SUBMODULE}" "${PATCH_DIR_VERL}/0004-linear-lr-scheduler.patch"
apply_one "${VERL_SUBMODULE}" "${PATCH_DIR_VERL}/0005-truncated-rollout-mask.patch"
apply_one "${VERL_SUBMODULE}" "${PATCH_DIR_VERL}/0006-rollout-corr-distribution.patch"

sub_status=$(git -C "${VERL_SUBMODULE}" status --porcelain --untracked-files=no)
expected_sub=$' M verl/__init__.py\n M verl/experimental/agent_loop/single_turn_agent_loop.py\n M verl/trainer/ppo/rollout_corr_helper.py\n M verl/utils/torch_functional.py\n M verl/utils/vllm/rocm_vllm_moe_expert_map.py\n M verl/workers/config/optimizer.py\n M verl/workers/engine/fsdp/transformer_impl.py\n M verl/workers/rollout/vllm_rollout/vllm_async_server.py'
if [[ "${sub_status}" != "${expected_sub}" ]]; then
    echo "ERROR: unexpected tracked changes in third_party/verl:" >&2
    echo "${sub_status}" >&2
    exit 1
fi

root_status=$(git -C "${VERL_DAS_ROOT}" status --porcelain --untracked-files=no)
unexpected=$(printf '%s\n' "${root_status}" | grep -v -E '^( M|m ) (hcu_verl/adaptor/verl_adaptor\.py|third_party/verl)$' || true)
if [[ -n "${unexpected}" ]]; then
    echo "ERROR: unexpected tracked changes in verl-das:" >&2
    echo "${unexpected}" >&2
    exit 1
fi

echo "OK: base tree contains only the expected DCU and framework patches"
git -C "${VERL_DAS_ROOT}" status --short

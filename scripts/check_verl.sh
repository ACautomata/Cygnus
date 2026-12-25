#!/usr/bin/env bash
# Reject deployments containing old source patches before importing verl.
set -euo pipefail
root=${VERL_DAS_ROOT:?set VERL_DAS_ROOT}
for tree in "$root" "$root/third_party/verl"; do
    state=$(git -C "$tree" status --porcelain --ignore-submodules=none)
    if [[ -n "$state" ]]; then
        echo "Use a clean checkout for the Cygnus plugin: $tree" >&2
        echo "$state" >&2
        exit 1
    fi
done
[[ $(git -C "$root/third_party/verl" rev-parse HEAD) == 88512193628b95f24916c0898d51a8a877d09203 ]] || {
    echo "Expected pinned verl 88512193" >&2
    exit 1
}

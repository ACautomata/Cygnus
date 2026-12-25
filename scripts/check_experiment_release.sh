#!/usr/bin/env bash
# Run before submission and again on the training host. No network or writes.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
revision=$(git -C "$root" rev-parse --verify HEAD)
branch=$(git -C "$root" branch --show-current)
release_pattern='^release/[0-9]+\.[0-9]+\.[0-9]+$'

# A frozen deployment may be detached. Only accept an exact release tip.
# Never infer a release from the SHA when a feature branch is checked out.
if [[ -z "$branch" ]]; then
    refs=$(git -C "$root" for-each-ref --points-at="$revision" \
        --format='%(refname:strip=3)' refs/remotes/origin/release/)
    while IFS= read -r ref; do
        if [[ "$ref" =~ $release_pattern ]]; then
            branch=$ref
            break
        fi
    done <<< "$refs"
fi
if [[ ! "$branch" =~ $release_pattern ]]; then
    echo "ERROR: experiments require release/<x.y.z>; found ${branch:-unverified detached HEAD} at $revision" >&2
    exit 2
fi
state=$(git -C "$root" status --porcelain --untracked-files=normal --ignore-submodules=none)
if [[ -n "$state" ]]; then
    echo "ERROR: submit a clean release checkout so the experiment matches $revision" >&2
    exit 2
fi
printf 'Experiment source: %s %s\n' "$branch" "$revision"

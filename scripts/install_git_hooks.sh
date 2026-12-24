#!/usr/bin/env bash
# Point this repository's Git hooks at the versioned .githooks directory.
# Local hooks give fast feedback only; the enforcement boundary is the
# contribution-policy pull-request workflow. Run once per clone/worktree.
set -euo pipefail

root="$(git rev-parse --show-toplevel)"
if [[ ! -d "$root/.githooks" ]]; then
  echo "missing $root/.githooks" >&2
  exit 1
fi

git config core.hooksPath .githooks
chmod +x "$root/.githooks/"*

python_bin="$(command -v python3 || true)"
if [[ -z "$python_bin" ]]; then
  echo "python3 is required by the contribution-policy hooks" >&2
  exit 1
fi

echo "core.hooksPath=$(git config --get core.hooksPath)"
echo "python3=$python_bin"
echo "Local hooks installed. CI remains the enforcement layer."

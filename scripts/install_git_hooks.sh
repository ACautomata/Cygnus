#!/usr/bin/env bash
# Point this repository's Git hooks at the versioned .githooks directory.
# Local hooks give fast feedback only; the enforcement boundary is the
# git-flow pull-request workflow. Run once per clone/worktree.
set -euo pipefail

root="$(git rev-parse --show-toplevel)"
if [[ ! -d "$root/.githooks" ]]; then
  echo "missing $root/.githooks" >&2
  exit 1
fi

python_bin="$(command -v python3 || true)"
if ! "$python_bin" -c "import tomllib"; then
  echo "Git hooks require Python 3.11+" >&2
  exit 1
fi

git config core.hooksPath .githooks
chmod +x "$root/.githooks/"{commit-msg,pre-commit,pre-push}

echo "core.hooksPath=$(git config --get core.hooksPath)"
echo "python3=$python_bin"
echo "Local hooks installed. CI remains the enforcement layer."

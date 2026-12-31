#!/usr/bin/env python3
"""Reconcile Cygnus-specific labels and Claude Code plugins.

Git Flow rulesets, branch protection, the ``develop`` branch, ``delete_branch_on_merge``
and AI review CI are owned by the Sagittarius plugin (``/sagittarius:init``). Local git
hooks and auto-mode soft-deny sync are not managed here, and Actions secrets are never
uploaded or written by this script.

Usage:
    python3 .github/scripts/bootstrap_repo.py --dry-run   # preview actions
    python3 .github/scripts/bootstrap_repo.py             # reconcile labels and plugins
    python3 .github/scripts/bootstrap_repo.py --auto      # non-interactive, always exits 0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRIAGE_DOC = ROOT / "docs" / "agents" / "triage-labels.md"
ENV_FILE = ROOT / ".env"

LABEL_SPECS = [
    ("needs-triage", "e4e669", "Maintainer needs to evaluate this issue"),
    ("needs-info", "d876e3", "Waiting on reporter for more information"),
    ("ready-for-agent", "0e8a16", "Fully specified, ready for an AFK agent"),
    ("ready-for-human", "1d76db", "Requires human implementation"),
    ("wontfix", "ffffff", "Will not be actioned"),
    ("claude-review:auto", "1d76db", "Subscribe this PR to Sagittarius read-only AI review"),
]

PLUGINS = [
    ("mattpocock/skills", "mattpocock-skills@mattpocock"),
    ("cursor/plugins", "pstack@cursor-plugins"),
]


class Bootstrapper:
    """Apply only Cygnus-specific label and plugin reconciliation steps."""

    def __init__(self, *, auto: bool = False, dry_run: bool = False) -> None:
        self.auto = auto
        self.dry_run = dry_run
        self.actions: list[str] = []
        self.warnings: list[str] = []
        self.timeout = 15 if auto else 60
        self.done: dict[str, bool] = {} if dry_run else self.load_state()

    def run_cmd(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        input_text: str | None = None,
        timeout: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        merged_env = dict(os.environ)
        if env:
            merged_env.update(env)
        try:
            return subprocess.run(
                cmd,
                cwd=ROOT,
                env=merged_env,
                input=input_text,
                text=True,
                capture_output=True,
                timeout=timeout or self.timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return subprocess.CompletedProcess(cmd, 127, "", str(exc))

    def gh(
        self,
        *args: str,
        env: dict[str, str] | None = None,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return self.run_cmd(["gh", *args], env=env, input_text=input_text)

    def state_path(self) -> Path | None:
        result = self.run_cmd(["git", "rev-parse", "--git-common-dir"])
        if result.returncode != 0:
            return None
        git_dir = Path(result.stdout.strip())
        if not git_dir.is_absolute():
            git_dir = ROOT / git_dir
        return git_dir / "cygnus-bootstrap-state.json"

    def load_state(self) -> dict[str, bool]:
        path = self.state_path()
        if path is None or not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
        return data if isinstance(data, dict) else {}

    def save_state(self) -> None:
        if self.dry_run or not self.auto:
            return
        path = self.state_path()
        if path is not None:
            path.write_text(json.dumps(self.done, indent=2) + "\n", encoding="utf-8")

    def env_file_values(self) -> dict[str, str]:
        values: dict[str, str] = {}
        if not ENV_FILE.is_file():
            return values
        for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            values[key.strip().removeprefix("export ")] = value.strip().strip("'\"")
        return values

    def admin_env(self) -> dict[str, str] | None:
        token = os.environ.get("GH_ADMIN_TOKEN") or self.env_file_values().get("GH_ADMIN_TOKEN")
        if token:
            return {"GH_TOKEN": token, "GITHUB_TOKEN": token}
        return None

    def triage_labels(self) -> list[str]:
        # Read only the triage-role table (up to the first non-table block) so
        # sibling tables are not parsed.
        labels: list[str] = []
        column: int | None = None
        if TRIAGE_DOC.is_file():
            for line in TRIAGE_DOC.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped.startswith("|"):
                    if labels:
                        break
                    continue
                cells = [c.strip() for c in stripped.strip("|").split("|")]
                if column is None:
                    if "Label in our tracker" in cells:
                        column = cells.index("Label in our tracker")
                    elif len(cells) == 2 and cells[0] == "Label":
                        column = 0
                    continue
                if set(cells[column]) <= set("-: ") or cells[column].startswith("Label"):
                    continue
                label = cells[column].strip("`")
                if label and label not in labels:
                    labels.append(label)
        return labels or [label for label, _, _ in LABEL_SPECS[:5]]

    def step_labels(self) -> None:
        if self.done.get("labels"):
            return
        env = self.admin_env()
        listed = self.gh("label", "list", "--limit", "200", "--json", "name", env=env)
        if listed.returncode != 0:
            self.warnings.append(
                f"could not list labels: {listed.stderr.strip()} "
                "(token needs Issues/Labels write access; set GH_ADMIN_TOKEN in .env if `gh auth token` lacks permission)"
            )
            return
        existing = {item["name"] for item in json.loads(listed.stdout or "[]")}
        colors = {label: (color, desc) for label, color, desc in LABEL_SPECS}
        wanted = list(dict.fromkeys([*self.triage_labels(), "claude-review:auto"]))
        missing = [label for label in wanted if label not in existing]
        if not missing:
            self.done["labels"] = True
            return
        failed = False
        for label in missing:
            color, desc = colors.get(label, ("ededed", ""))
            if self.dry_run:
                self.actions.append(f"would create label {label}")
                continue
            created = self.gh("label", "create", label, "--color", color, "--description", desc, env=env)
            if created.returncode == 0:
                self.actions.append(f"created label {label}")
            else:
                failed = True
                self.warnings.append(f"could not create label {label}: {created.stderr.strip()}")
        if not failed and not self.dry_run:
            self.done["labels"] = True

    def step_plugins(self) -> None:
        if self.done.get("plugins"):
            return
        listed = self.run_cmd(["claude", "plugin", "list", "--json"])
        if listed.returncode != 0:
            self.warnings.append("could not list Claude plugins (is `claude` CLI on PATH?)")
            return
        try:
            data = json.loads(listed.stdout or "[]")
        except json.JSONDecodeError:
            data = []
        items = data if isinstance(data, list) else data.get("plugins", []) if isinstance(data, dict) else []
        statuses: dict[str, bool] = {}
        for item in items:
            if isinstance(item, dict):
                pid = item.get("id") or item.get("pluginId") or item.get("name")
                if pid and pid not in statuses:
                    statuses[pid] = item.get("enabled") is not False
        ok = True
        for repo, plugin_id in PLUGINS:
            state = statuses.get(plugin_id)
            if state is True:
                continue
            if self.dry_run:
                self.actions.append(f"would {'enable' if state is False else 'install'} Claude plugin {plugin_id}")
                continue
            if state is False:
                result = self.run_cmd(["claude", "plugin", "enable", plugin_id])
            else:
                self.run_cmd(["claude", "plugin", "marketplace", "add", repo])
                result = self.run_cmd(["claude", "plugin", "install", plugin_id, "--yes"], timeout=90)
            if result.returncode == 0:
                self.actions.append(f"enabled Claude plugin {plugin_id}")
            else:
                ok = False
                self.warnings.append(f"could not enable {plugin_id}: {result.stderr.strip() or result.stdout.strip()}")
        if ok and not self.dry_run:
            self.done["plugins"] = True

    def execute(self) -> int:
        self.step_labels()
        self.step_plugins()
        self.save_state()

        if self.auto and not (self.actions or self.warnings):
            return 0

        lines: list[str] = []
        if self.actions:
            prefix = "[dry-run] " if self.dry_run else ""
            lines.append("Cygnus bootstrap:")
            lines.extend(f"- {prefix}{item}" for item in self.actions)
        if self.warnings:
            lines.append("Cygnus bootstrap needs attention:")
            lines.extend(f"- {item}" for item in self.warnings)
        if lines:
            print("\n".join(lines))
        if self.auto:
            return 0
        return 0 if not self.warnings else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reconcile Cygnus labels and Claude Code plugins.")
    parser.add_argument("--auto", action="store_true", help="non-interactive mode; always exits 0")
    parser.add_argument("--dry-run", action="store_true", help="print actions without applying")
    args = parser.parse_args(argv)
    return Bootstrapper(auto=args.auto, dry_run=args.dry_run).execute()


if __name__ == "__main__":
    sys.exit(main())

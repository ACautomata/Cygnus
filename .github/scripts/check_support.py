"""Shared helpers for the deterministic validation checks.

The facade and checks share a result shape and read-only Git file listings.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CheckOutcome:
    name: str
    status: str
    reason: str = ""
    command: list[str] = field(default_factory=list)
    returncode: int | None = None
    output: str = ""


class GitFiles:
    """Read-only git file listings used by the validation checks."""

    def run(self, root: Path, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def lines(self, root: Path, *args: str) -> list[str] | None:
        completed = self.run(root, *args)
        if completed.returncode != 0:
            return None
        return [line for line in completed.stdout.splitlines() if line.strip()]

    def tracked(self, root: Path) -> list[str] | None:
        return self.lines(root, "ls-files")

    def untracked(self, root: Path) -> list[str] | None:
        return self.lines(root, "ls-files", "--others", "--exclude-standard")

    def all_files(self, root: Path) -> list[str] | None:
        tracked = self.tracked(root)
        untracked = self.untracked(root)
        if tracked is None or untracked is None:
            return None
        return sorted(set(tracked) | set(untracked))

    def changed(self, root: Path, base: str) -> list[str]:
        tracked = self.run(
            root, "diff", "--name-only", "--diff-filter=ACMR", base
        )
        if tracked.returncode != 0:
            raise RuntimeError(
                tracked.stderr.strip()
                or f"git diff --name-only --diff-filter=ACMR {base} failed"
            )
        untracked = self.run(root, "ls-files", "--others", "--exclude-standard")
        if untracked.returncode != 0:
            raise RuntimeError(
                untracked.stderr.strip()
                or "git ls-files --others --exclude-standard failed"
            )
        lines = tracked.stdout.splitlines() + untracked.stdout.splitlines()
        return sorted({line for line in lines if line.strip()})


class FileWalk:
    """Fallback filesystem listing when a directory is not a git repository."""

    def files(self, root: Path, skipped_dirs: set[str] | frozenset[str]) -> list[str]:
        found: list[str] = []
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if any(part in skipped_dirs for part in relative.parts):
                continue
            found.append(relative.as_posix())
        return sorted(found)

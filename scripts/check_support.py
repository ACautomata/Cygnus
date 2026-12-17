"""Shared helpers for the deterministic validation checks.

The facade and the individual checks share one result shape, one fenced-block
extractor, and one read-only git file listing so the checks report the same
fields and interpret the same document format.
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


class FencedBlock:
    """Extract the body of a fenced block identified by its info string."""

    @staticmethod
    def extract(
        text: str,
        fence: str,
        *,
        error_type: type[Exception],
        label: str,
    ) -> str:
        marker = f"```{fence}"
        start = text.find(marker)
        if start == -1:
            raise error_type(f"{label} ```{fence} not found")
        start += len(marker)
        end = text.find("```", start)
        if end == -1:
            raise error_type(f"{label} ```{fence} is not closed")
        return text[start:end]


class GitFiles:
    """Read-only git file listings used by the validation checks."""

    @staticmethod
    def run(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    @classmethod
    def lines(cls, root: Path, *args: str) -> list[str] | None:
        completed = cls.run(root, *args)
        if completed.returncode != 0:
            return None
        return [line for line in completed.stdout.splitlines() if line.strip()]

    @classmethod
    def tracked(cls, root: Path) -> list[str] | None:
        return cls.lines(root, "ls-files")

    @classmethod
    def untracked(cls, root: Path) -> list[str] | None:
        return cls.lines(root, "ls-files", "--others", "--exclude-standard")

    @classmethod
    def all_files(cls, root: Path) -> list[str] | None:
        tracked = cls.tracked(root)
        untracked = cls.untracked(root)
        if tracked is None or untracked is None:
            return None
        return sorted(set(tracked) | set(untracked))

    @classmethod
    def changed(cls, root: Path, base: str) -> list[str]:
        tracked = cls.run(
            root, "diff", "--name-only", "--diff-filter=ACMR", base
        )
        if tracked.returncode != 0:
            raise RuntimeError(
                tracked.stderr.strip()
                or f"git diff --name-only --diff-filter=ACMR {base} failed"
            )
        untracked = cls.run(root, "ls-files", "--others", "--exclude-standard")
        if untracked.returncode != 0:
            raise RuntimeError(
                untracked.stderr.strip()
                or "git ls-files --others --exclude-standard failed"
            )
        lines = tracked.stdout.splitlines() + untracked.stdout.splitlines()
        return sorted({line for line in lines if line.strip()})


class FileWalk:
    """Fallback filesystem listing when a directory is not a git repository."""

    @staticmethod
    def files(root: Path, skipped_dirs: set[str] | frozenset[str]) -> list[str]:
        found: list[str] = []
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if any(part in skipped_dirs for part in relative.parts):
                continue
            found.append(relative.as_posix())
        return sorted(found)

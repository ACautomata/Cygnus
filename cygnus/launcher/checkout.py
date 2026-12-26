"""Read-only deployment checks shared by launchers and CLI commands."""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Checkout:
    root: Path

    def git(self, *args: str) -> str:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(self.root), *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.rstrip("\n")

    def status(self) -> str:
        return self.git(
            "status",
            "--porcelain",
            "--ignore-submodules=none",
            "--untracked-files=normal",
        )

    def source_revision(self) -> tuple[str, str]:
        head = self.git("rev-parse", "--short", "HEAD")
        return head, head + ("-dirty" if self.status() else "")

    def release(self) -> tuple[str, str]:
        revision = self.git("rev-parse", "--verify", "HEAD")
        branch = self.git("branch", "--show-current")
        pattern = re.compile(r"release/[0-9]+\.[0-9]+\.[0-9]+")
        if not branch:
            refs = self.git(
                "for-each-ref",
                f"--points-at={revision}",
                "--format=%(refname:strip=3)",
                "refs/remotes/origin/release/",
            )
            branch = next(
                (ref for ref in refs.splitlines() if pattern.fullmatch(ref)),
                "unverified detached HEAD",
            )
        if not pattern.fullmatch(branch):
            raise ValueError(
                f"ERROR: experiments require release/<x.y.z>; found {branch} at {revision}"
            )
        if self.status():
            raise ValueError(
                f"ERROR: submit a clean release checkout so the experiment matches {revision}"
            )
        return branch, revision

    def check_verl(self) -> None:
        verl = Checkout(self.root / "third_party/verl")
        for tree in (self, verl):
            state = tree.status()
            if state:
                raise ValueError(
                    f"Use a clean checkout for the Cygnus plugin: {tree.root}\n{state}"
                )
        if verl.git("rev-parse", "HEAD") != "88512193628b95f24916c0898d51a8a877d09203":
            raise ValueError("Expected pinned verl 88512193")

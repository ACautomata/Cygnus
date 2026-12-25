"""Exercise parallel worktrees and serialized merges."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALIDATE = ROOT / "scripts" / "validate.py"


class WorkspaceHarness:
    """Create temporary git repositories and worktrees for the drill."""

    @staticmethod
    def git(cwd: Path, *args: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return completed.stdout.strip()

    @classmethod
    def init_repo(cls, path: Path) -> None:
        path.mkdir(parents=True)
        cls.git(path, "init", "-q", "-b", "main")
        cls.git(path, "config", "user.email", "test@example.com")
        cls.git(path, "config", "user.name", "Test")
        (path / "base.txt").write_text("base\n")
        cls.git(path, "add", "-A")
        cls.git(path, "commit", "-q", "-m", "base")
        cls.git(path, "branch", "develop")

    @classmethod
    def add_worktree(
        cls,
        repo: Path,
        path: Path,
        branch: str,
        *,
        start_point: str | None = None,
    ) -> None:
        args = ["worktree", "add"]
        if start_point is not None:
            args += ["-b", branch]
        args += [str(path), start_point or branch]
        cls.git(repo, *args)

    @classmethod
    def commit_file(
        cls, worktree: Path, relative: str, content: str, message: str
    ) -> str:
        target = worktree / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        cls.git(worktree, "add", relative)
        cls.git(worktree, "commit", "-q", "-m", message)
        return cls.git(worktree, "rev-parse", "HEAD")


def test_parallel_implementers_keep_independent_worktrees_and_serialized_merges(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    WorkspaceHarness.init_repo(repo)
    integration = tmp_path / "wt-develop"
    ticket_a = tmp_path / "wt-ticket-161"
    ticket_b = tmp_path / "wt-ticket-162"
    WorkspaceHarness.add_worktree(repo, integration, "develop")
    WorkspaceHarness.add_worktree(repo, ticket_a, "feature/161-alpha", start_point="develop")
    WorkspaceHarness.add_worktree(repo, ticket_b, "feature/162-beta", start_point="develop")

    # Two implementers work in their own fixed directories and branches.
    commit_a = WorkspaceHarness.commit_file(ticket_a, "a.txt", "from 161\n", "feat: 161")
    commit_b = WorkspaceHarness.commit_file(ticket_b, "b.txt", "from 162\n", "feat: 162")

    assert WorkspaceHarness.git(ticket_a, "rev-parse", "--abbrev-ref", "HEAD") == "feature/161-alpha"
    assert WorkspaceHarness.git(ticket_b, "rev-parse", "--abbrev-ref", "HEAD") == "feature/162-beta"
    assert WorkspaceHarness.git(integration, "rev-parse", "--abbrev-ref", "HEAD") == "develop"
    assert commit_a != commit_b

    # Branches and directories stay independent: no cross-visibility.
    assert (ticket_a / "a.txt").is_file() and not (ticket_a / "b.txt").exists()
    assert (ticket_b / "b.txt").is_file() and not (ticket_b / "a.txt").exists()
    assert not (integration / "a.txt").exists()
    assert not (integration / "b.txt").exists()
    subprocess.run(
        ["git", "-C", str(ticket_a), "merge-base", "--is-ancestor", commit_b, "HEAD"],
        check=False,
        capture_output=True,
    ).returncode != 0

    # Coordinator merges serially in the integration worktree.
    WorkspaceHarness.git(integration, "merge", "--no-ff", "-q", "-m", "merge 161", "feature/161-alpha")
    assert (integration / "a.txt").is_file() and not (integration / "b.txt").exists()
    WorkspaceHarness.git(integration, "merge", "--no-ff", "-q", "-m", "merge 162", "feature/162-beta")
    assert (integration / "a.txt").is_file() and (integration / "b.txt").is_file()

    merge_log = WorkspaceHarness.git(integration, "log", "--merges", "--format=%s")
    assert merge_log.splitlines() == ["merge 162", "merge 161"]

    # Implementer worktrees are untouched by integration writes.
    assert WorkspaceHarness.git(ticket_a, "rev-parse", "--abbrev-ref", "HEAD") == "feature/161-alpha"
    assert WorkspaceHarness.git(ticket_b, "rev-parse", "--abbrev-ref", "HEAD") == "feature/162-beta"
    assert WorkspaceHarness.git(ticket_a, "rev-parse", "HEAD") == commit_a
    assert WorkspaceHarness.git(ticket_b, "rev-parse", "HEAD") == commit_b
    assert not (ticket_a / "b.txt").exists()
    assert not (ticket_b / "a.txt").exists()

    # Every worktree used by the drill lives inside this test's temp dir.
    listed = WorkspaceHarness.git(repo, "worktree", "list", "--porcelain")
    worktree_paths = [
        line.split(" ", 1)[1] for line in listed.splitlines() if line.startswith("worktree ")
    ]
    assert worktree_paths
    for path in worktree_paths:
        assert Path(path).resolve().is_relative_to(tmp_path.resolve())

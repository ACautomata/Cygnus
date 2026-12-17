"""Workspace, merge, and validation protocol: single source of truth and drill.

The protocol is a durable agent navigation document.  These tests check that it
states the required operating rules, that the always-loaded ``AGENTS.md`` only
navigates to it (and to the validation facade) with resolving paths, and that a
real temporary git-worktree drill keeps parallel implementers on independent
directories and branches while the coordinator merges serially in the
integration worktree.  Everything runs offline in temporary directories and
never reads another session's private materials.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "agents" / "workspace-protocol.md"
AGENTS = ROOT / "AGENTS.md"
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
        (path / "README.md").write_text("base\n")
        cls.git(path, "add", "-A")
        cls.git(path, "commit", "-q", "-m", "base")
        cls.git(path, "branch", "integration/spec-154")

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


def test_protocol_document_states_the_required_rules() -> None:
    assert PROTOCOL.is_file(), PROTOCOL
    text = PROTOCOL.read_text(encoding="utf-8")
    lowered = text.lower()

    # Existing session-level worktree instructions take precedence.
    assert "precedence" in lowered
    assert "session-level worktree" in lowered

    # Coordinator pre-creates isolated ticket worktrees; implementer stays fixed.
    assert "coordinator" in lowered
    assert "isolated ticket worktree" in lowered
    assert "fixed absolute" in lowered
    assert "enterworktree" in lowered
    assert "exitworktree" in lowered
    assert "switch" in lowered

    # Handoff fields and the "notification alone is not a handoff" rule.
    for field in (
        "branch",
        "commit sha",
        "targeted checks",
        "unresolved failures",
        "integration boundaries",
    ):
        assert field in lowered, field
    assert "completion notification alone is not a handoff" in lowered

    # Serialized coordinator merges; merger only for conflict judgment.
    assert "serially" in lowered
    assert "integration worktree" in lowered
    assert "merger" in lowered
    assert "conflict" in lowered
    assert "no concurrent writers" in lowered or "no other writer" in lowered

    # Layered validation.
    assert "after each merge" in lowered
    assert "shared production-contract tests" in lowered
    assert "once at integration completion" in lowered
    assert "invalidate" in lowered
    assert "scripts/validate.py" in text
    for scope in ("ticket", "merge", "full", "proof"):
        assert scope in lowered, scope

    # Background work via completion notifications, not polling.
    assert "completion notification" in lowered
    assert "poll" in lowered
    assert "status" in lowered and "logs" in lowered and "worktree" in lowered

    # Navigation to sibling protocols owned by other tickets.
    assert "document policy" in lowered
    assert "proof-build protocol" in lowered


def test_agents_md_navigation_pointers_resolve() -> None:
    text = AGENTS.read_text(encoding="utf-8")
    referenced = set(re.findall(r"(?:docs|scripts)/[A-Za-z0-9_./-]+", text))

    assert "docs/agents/workspace-protocol.md" in referenced
    assert "scripts/validate.py" in referenced
    for relative in sorted(referenced):
        assert (ROOT / relative).exists(), relative

    # Always-loaded instructions navigate; they do not duplicate the protocol.
    assert "EnterWorktree" not in text
    assert "ExitWorktree" not in text
    assert "serially" not in text.lower()


def test_parallel_implementers_keep_independent_worktrees_and_serialized_merges(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    WorkspaceHarness.init_repo(repo)
    integration = tmp_path / "wt-integration"
    ticket_a = tmp_path / "wt-ticket-161"
    ticket_b = tmp_path / "wt-ticket-162"
    WorkspaceHarness.add_worktree(repo, integration, "integration/spec-154")
    WorkspaceHarness.add_worktree(repo, ticket_a, "ticket/161", start_point="integration/spec-154")
    WorkspaceHarness.add_worktree(repo, ticket_b, "ticket/162", start_point="integration/spec-154")

    # Two implementers work in their own fixed directories and branches.
    commit_a = WorkspaceHarness.commit_file(ticket_a, "a.txt", "from 161\n", "feat: 161")
    commit_b = WorkspaceHarness.commit_file(ticket_b, "b.txt", "from 162\n", "feat: 162")

    assert WorkspaceHarness.git(ticket_a, "rev-parse", "--abbrev-ref", "HEAD") == "ticket/161"
    assert WorkspaceHarness.git(ticket_b, "rev-parse", "--abbrev-ref", "HEAD") == "ticket/162"
    assert WorkspaceHarness.git(integration, "rev-parse", "--abbrev-ref", "HEAD") == "integration/spec-154"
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
    WorkspaceHarness.git(integration, "merge", "--no-ff", "-q", "-m", "merge 161", "ticket/161")
    assert (integration / "a.txt").is_file() and not (integration / "b.txt").exists()
    WorkspaceHarness.git(integration, "merge", "--no-ff", "-q", "-m", "merge 162", "ticket/162")
    assert (integration / "a.txt").is_file() and (integration / "b.txt").is_file()

    merge_log = WorkspaceHarness.git(integration, "log", "--merges", "--format=%s")
    assert merge_log.splitlines() == ["merge 162", "merge 161"]

    # Implementer worktrees are untouched by integration writes.
    assert WorkspaceHarness.git(ticket_a, "rev-parse", "--abbrev-ref", "HEAD") == "ticket/161"
    assert WorkspaceHarness.git(ticket_b, "rev-parse", "--abbrev-ref", "HEAD") == "ticket/162"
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

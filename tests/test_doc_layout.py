"""Document policy and deterministic ``doc-layout`` check.

These tests drive the check through the shared validation facade
(``scripts/validate.py --scope full --check doc-layout``) in temporary
repository roots, exactly as a maintainer and CI do.  No test needs network
access, GitHub write access, or a personal worktree.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VALIDATE = ROOT / "scripts" / "validate.py"
DOC_LAYOUT = ROOT / "scripts" / "doc_layout.py"
POLICY = ROOT / "docs" / "agents" / "document-policy.md"
FENCE_OPEN = "```json doc-layout-policy"
FENCE_CLOSE = "```"
REQUIRED_CATEGORIES = {
    "agent-navigation",
    "adr",
    "research",
    "paper-wiki",
    "operational-recipes",
    "proof-package",
}


class DocLayoutHarness:
    """Build temporary repository roots and drive the doc-layout check."""

    @staticmethod
    def make_root(tmp_path: Path, *, with_policy: bool = True) -> Path:
        root = tmp_path / "repo"
        (root / "scripts").mkdir(parents=True)
        (root / "tests").mkdir(parents=True)
        for name in (
            "validate.py",
            "check_support.py",
            "contribution_policy.py",
            "doc_layout.py",
            "python_standards.py",
            "requirement_trace.py",
            "proof_counts.py",
        ):
            shutil.copy(
                ROOT / "scripts" / name, root / "scripts" / name
            )
        if with_policy:
            target = root / "docs" / "agents" / "document-policy.md"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(POLICY, target)
        return root

    @staticmethod
    def write_doc(
        root: Path, relative: str, text: str = "# Title\n\nBody.\n"
    ) -> Path:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return target

    @staticmethod
    def run_doc_layout(
        root: Path,
    ) -> tuple[subprocess.CompletedProcess[str], dict]:
        result = subprocess.run(
            [
                sys.executable,
                str(root / "scripts" / "validate.py"),
                "--scope",
                "full",
                "--check",
                "doc-layout",
                "--json",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.stdout.strip(), result.stderr
        payload = json.loads(result.stdout)
        assert [check["name"] for check in payload["checks"]] == [
            "doc-layout"
        ]
        return result, payload["checks"][0]

    @staticmethod
    def read_policy_block(root: Path) -> dict:
        text = (root / "docs" / "agents" / "document-policy.md").read_text(
            encoding="utf-8"
        )
        start = text.index(FENCE_OPEN) + len(FENCE_OPEN)
        end = text.index(FENCE_CLOSE, start)
        return json.loads(text[start:end])

    @staticmethod
    def write_policy_block(root: Path, policy: dict) -> None:
        path = root / "docs" / "agents" / "document-policy.md"
        text = path.read_text(encoding="utf-8")
        start = text.index(FENCE_OPEN) + len(FENCE_OPEN)
        end = text.index(FENCE_CLOSE, start)
        replacement = (
            "\n" + json.dumps(policy, indent=2, ensure_ascii=False) + "\n"
        )
        path.write_text(
            text[:start] + replacement + text[end:], encoding="utf-8"
        )

    @staticmethod
    def git(root: Path, *args: str) -> None:
        subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
        )

    @classmethod
    def init_git_repo(cls, root: Path) -> None:
        cls.git(root, "init", "-q")
        cls.git(root, "config", "user.email", "test@example.com")
        cls.git(root, "config", "user.name", "Test")
        cls.git(root, "add", "-A")
        cls.git(root, "commit", "-q", "-m", "base")


def test_accepted_durable_categories_pass(tmp_path: Path) -> None:
    root = DocLayoutHarness.make_root(tmp_path)
    for relative in (
        "AGENTS.md",
        "README.md",
        "GLOSSARY.md",
        "docs/agents/domain.md",
        "docs/adr/0009-example-decision.md",
        "docs/research/durable-conclusion.md",
        "docs/wiki/rlcr/README.md",
        "docs/wiki/rlcr/data/paper_tables.json",
        "docs/two-arm-recipes.md",
        "patches/dcu/README.md",
        "proofs/README.md",
        "proofs/docs/research/measurability.md",
        "proofs/tex/main.tex",
        ".claude/skills/verify-cygnus/SKILL.md",
    ):
        DocLayoutHarness.write_doc(root, relative)

    result, check = DocLayoutHarness.run_doc_layout(root)

    assert result.returncode == 0, result.stdout + result.stderr
    assert check["status"] == "passed"


def test_unclassified_new_document_is_rejected(tmp_path: Path) -> None:
    root = DocLayoutHarness.make_root(tmp_path)
    DocLayoutHarness.write_doc(root, "docs/misc/random-notes.md")

    result, check = DocLayoutHarness.run_doc_layout(root)

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "docs/misc/random-notes.md" in check["output"]


def test_new_directory_cannot_bypass_the_policy(tmp_path: Path) -> None:
    root = DocLayoutHarness.make_root(tmp_path)
    DocLayoutHarness.write_doc(root, "docs/new-category/guide.md")

    result, check = DocLayoutHarness.run_doc_layout(root)

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "docs/new-category/guide.md" in check["output"]


def test_new_category_requires_an_explicit_policy_change(tmp_path: Path) -> None:
    root = DocLayoutHarness.make_root(tmp_path)
    DocLayoutHarness.write_doc(root, "docs/new-category/guide.md")
    _, before = DocLayoutHarness.run_doc_layout(root)
    assert before["status"] == "failed"

    policy = DocLayoutHarness.read_policy_block(root)
    policy["categories"].append(
        {
            "id": "new-category",
            "audience": "researchers",
            "lifetime": "durable",
            "paths": ["docs/new-category/**"],
            "admission": "durable reference material admitted by an explicit policy change",
        }
    )
    DocLayoutHarness.write_policy_block(root, policy)

    result, after = DocLayoutHarness.run_doc_layout(root)

    assert result.returncode == 0, result.stdout + result.stderr
    assert after["status"] == "passed"


def test_policy_category_without_admission_criteria_is_rejected(tmp_path: Path) -> None:
    root = DocLayoutHarness.make_root(tmp_path)
    policy = DocLayoutHarness.read_policy_block(root)
    del policy["categories"][0]["admission"]
    DocLayoutHarness.write_policy_block(root, policy)

    result, check = DocLayoutHarness.run_doc_layout(root)

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "admission" in check["output"]


@pytest.mark.parametrize(
    "relative",
    [
        "docs/research/spec-999-implementation-report.md",
        "docs/agents/ticket-158-handoff.md",
        "docs/research/coordination-notes.md",
        "docs/research/experiment-log.md",
        "docs/research/run-log.md",
        "docs/run.log",
        "docs/scratch/todo.md",
    ],
)
def test_transient_report_paths_are_rejected(tmp_path: Path, relative: str) -> None:
    root = DocLayoutHarness.make_root(tmp_path)
    DocLayoutHarness.write_doc(root, relative)

    result, check = DocLayoutHarness.run_doc_layout(root)

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert relative in check["output"]


def test_transient_report_heading_is_rejected_even_in_an_allowed_directory(
    tmp_path: Path,
) -> None:
    root = DocLayoutHarness.make_root(tmp_path)
    DocLayoutHarness.write_doc(
        root,
        "docs/research/spec-999-summary.md",
        "# Implementation Report\n\nTicket #999 changed three files.\n",
    )

    result, check = DocLayoutHarness.run_doc_layout(root)

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "docs/research/spec-999-summary.md" in check["output"]


def test_untracked_new_document_is_rejected_in_a_git_repository(tmp_path: Path) -> None:
    root = DocLayoutHarness.make_root(tmp_path)
    DocLayoutHarness.init_git_repo(root)
    DocLayoutHarness.write_doc(root, "docs/misc/untracked.md")

    result, check = DocLayoutHarness.run_doc_layout(root)

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "docs/misc/untracked.md" in check["output"]


def test_missing_policy_with_documents_fails_closed(tmp_path: Path) -> None:
    root = DocLayoutHarness.make_root(tmp_path, with_policy=False)
    DocLayoutHarness.write_doc(root, "docs/research/durable-conclusion.md")

    result, check = DocLayoutHarness.run_doc_layout(root)

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "document-policy.md" in check["output"]


def test_check_is_deterministic_and_offline(tmp_path: Path) -> None:
    root = DocLayoutHarness.make_root(tmp_path)
    DocLayoutHarness.write_doc(root, "docs/research/durable-conclusion.md")
    DocLayoutHarness.write_doc(root, "docs/misc/random-notes.md")

    first = DocLayoutHarness.run_doc_layout(root)
    second = DocLayoutHarness.run_doc_layout(root)

    assert first[0].stdout == second[0].stdout
    assert first[1]["status"] == second[1]["status"] == "failed"

    source = DOC_LAYOUT.read_text(encoding="utf-8")
    for forbidden in (
        "requests",
        "urllib",
        "http.client",
        "socket",
        "https://",
        "http://",
        "gh ",
        "/Users/",
    ):
        assert forbidden not in source, forbidden


def test_real_repository_passes_doc_layout() -> None:
    result, check = DocLayoutHarness.run_doc_layout(ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    assert check["status"] == "passed"


def test_policy_defines_categories_by_audience_lifetime_and_admission() -> None:
    policy = DocLayoutHarness.read_policy_block(ROOT)

    categories = {category["id"]: category for category in policy["categories"]}
    assert REQUIRED_CATEGORIES <= set(categories)
    for category_id in REQUIRED_CATEGORIES:
        category = categories[category_id]
        assert category["audience"]
        assert category["lifetime"]
        assert category["admission"]
        assert category["paths"]

    out_of_tree = json.dumps(policy["out_of_tree"], ensure_ascii=False).lower()
    assert "github releases" in out_of_tree
    assert "persistent" in out_of_tree


def test_policy_records_existing_documents_and_transient_destinations() -> None:
    text = POLICY.read_text(encoding="utf-8")

    assert "spec-125-final-report.md" in text
    assert "GitHub Releases" in text
    assert "persistent" in text.lower()
    assert "No existing tracked document is demonstrably transient" in text


def test_agents_md_points_to_the_document_policy() -> None:
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")

    assert "docs/agents/document-policy.md" in agents
    assert POLICY.is_file()

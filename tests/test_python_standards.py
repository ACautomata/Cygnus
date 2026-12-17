"""Mechanical Python-standard gate on changed files.

These tests drive the ``python-standards`` check through the validation facade
in temporary Git repositories: positive and negative fixtures for every rule,
the documented exemptions, and the incremental baseline rules.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
VALIDATE = ROOT / "scripts" / "validate.py"
CHECK_MODULE = ROOT / "scripts" / "python_standards.py"
BASELINE_RELATIVE = "scripts/python_standards_baseline.json"

sys.path.insert(0, str(ROOT / "scripts"))
import python_standards  # noqa: E402


class StandardsRepo:
    """A temporary Git repository carrying the real validation facade."""

    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "scripts").mkdir(parents=True, exist_ok=True)
        (root / "tests").mkdir(parents=True, exist_ok=True)
        shutil.copy(VALIDATE, root / "scripts" / "validate.py")
        shutil.copy(CHECK_MODULE, root / "scripts" / "python_standards.py")
        shutil.copy(
            ROOT / "scripts" / "doc_layout.py", root / "scripts" / "doc_layout.py"
        )
        shutil.copy(
            ROOT / "scripts" / "requirement_trace.py",
            root / "scripts" / "requirement_trace.py",
        )
        shutil.copy(
            ROOT / "scripts" / "proof_counts.py", root / "scripts" / "proof_counts.py"
        )

    def git(self, *args: str) -> None:
        subprocess.run(
            ["git", "-C", str(self.root), *args],
            check=True,
            capture_output=True,
            text=True,
        )

    def init(self) -> None:
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        self.commit("base")

    def commit(self, message: str) -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)

    def write(self, relative: str, content: str) -> Path:
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def write_baseline(self, entries: list[dict[str, object]]) -> None:
        self.write(
            BASELINE_RELATIVE,
            json.dumps({"version": 1, "entries": entries}, indent=2) + "\n",
        )

    def run_check(self, *extra: str) -> tuple[subprocess.CompletedProcess[str], dict]:
        result = subprocess.run(
            [
                sys.executable,
                str(self.root / "scripts" / "validate.py"),
                "--scope",
                "full",
                "--check",
                "python-standards",
                *extra,
                "--json",
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.stdout.strip(), result.stderr
        payload = json.loads(result.stdout)
        return result, payload["checks"][0]


@pytest.fixture
def repo(tmp_path: Path) -> StandardsRepo:
    return StandardsRepo(tmp_path / "repo")


def test_no_python_changes_skips_without_scanning(repo: StandardsRepo) -> None:
    repo.write("cygnus/legacy.py", "def legacy_free_function():\n    return 1\n")
    repo.init()
    repo.write("README.md", "docs only\n")

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 0, result.stdout
    assert check["status"] == "skipped"
    assert "no changed Python files" in check["reason"]


def test_clean_changed_python_file_passes(repo: StandardsRepo) -> None:
    repo.init()
    repo.write(
        "cygnus/clean.py",
        "from __future__ import annotations\n\n\n"
        "class RewardPolicy:\n"
        "    def score(self, value: int) -> int:\n"
        "        return value\n",
    )

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 0, result.stdout
    assert check["status"] == "passed"


def test_module_level_business_function_is_rejected(repo: StandardsRepo) -> None:
    repo.init()
    repo.write("cygnus/business.py", "def compute_reward(x):\n    return x\n")

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 1
    assert check["status"] == "failed"
    assert "cygnus/business.py:1: free-function: compute_reward" in check["output"]


def test_function_local_import_is_rejected(repo: StandardsRepo) -> None:
    repo.init()
    repo.write(
        "cygnus/lazy.py",
        "class Loader:\n"
        "    def load(self):\n"
        "        import json\n"
        "        return json\n",
    )

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 1
    assert "cygnus/lazy.py:3: function-local-import: Loader.load:json" in check["output"]


def test_relative_import_is_rejected(repo: StandardsRepo) -> None:
    repo.init()
    repo.write(
        "cygnus/relative.py",
        "from .sibling import Thing\n\n\nclass User:\n    pass\n",
    )

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 1
    assert "cygnus/relative.py:1: relative-import" in check["output"]


def test_try_except_import_is_rejected(repo: StandardsRepo) -> None:
    repo.init()
    repo.write(
        "cygnus/optional.py",
        "try:\n"
        "    import torch\n"
        "except ImportError:\n"
        "    torch = None\n",
    )

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 1
    assert "cygnus/optional.py:2: try-except-import: <module>:torch" in check["output"]


def test_private_class_is_rejected(repo: StandardsRepo) -> None:
    repo.init()
    repo.write("cygnus/private.py", "class _Parser:\n    pass\n")

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 1
    assert "cygnus/private.py:1: private-class: _Parser" in check["output"]


@pytest.mark.parametrize(
    "name", ["Helper", "Utils", "Utility", "Common", "Misc", "Tools", "RewardHelper"]
)
def test_generic_helper_class_names_are_rejected(
    repo: StandardsRepo, name: str
) -> None:
    repo.init()
    repo.write("cygnus/generic.py", f"class {name}:\n    pass\n")

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 1
    assert f"cygnus/generic.py:1: generic-helper-class: {name}" in check["output"]


def test_underscore_package_directory_is_rejected(repo: StandardsRepo) -> None:
    repo.init()
    repo.write("cygnus/reward_domain/policy.py", "class Policy:\n    pass\n")

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 1
    assert "cygnus/reward_domain:1: underscore-package" in check["output"]


def test_exempt_data_structures_interfaces_and_glue_pass(repo: StandardsRepo) -> None:
    repo.init()
    repo.write(
        "cygnus/exempt.py",
        "from __future__ import annotations\n"
        "import abc\n"
        "import enum\n"
        "from dataclasses import dataclass\n"
        "from typing import NamedTuple, Protocol, TypeAlias\n\n"
        "MAX_RETRIES = 3\n"
        "RewardValue: TypeAlias = float\n\n\n"
        "@dataclass(frozen=True)\n"
        "class _Point:\n"
        "    x: int\n"
        "    y: int\n\n\n"
        "class _Pair(NamedTuple):\n"
        "    left: int\n"
        "    right: int\n\n\n"
        "class _State(enum.Enum):\n"
        "    READY = 'ready'\n\n\n"
        "class _Scorer(Protocol):\n"
        "    def score(self) -> float: ...\n\n\n"
        "class _Base(abc.ABC):\n"
        "    @abc.abstractmethod\n"
        "    def run(self) -> None: ...\n\n\n"
        "def main() -> None:\n"
        "    print('ok')\n\n\n"
        "if __name__ == '__main__':\n"
        "    def local_entry() -> None:\n"
        "        print('entry')\n\n"
        "    main()\n",
    )

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 0, check["output"]
    assert check["status"] == "passed"


def test_framework_and_pytest_constructs_pass(repo: StandardsRepo) -> None:
    repo.init()
    repo.write(
        "tests/test_framework.py",
        "import unittest\n"
        "import pytest\n"
        "import torch\n\n\n"
        "@pytest.fixture\n"
        "def reward_policy():\n"
        "    return 1\n\n\n"
        "def test_reward_policy(reward_policy):\n"
        "    assert reward_policy == 1\n\n\n"
        "def pytest_configure(config):\n"
        "    pass\n\n\n"
        "class TestUtils:\n"
        "    def test_inside(self):\n"
        "        assert True\n\n\n"
        "class _Model(torch.nn.Module):\n"
        "    pass\n\n\n"
        "class _Case(unittest.TestCase):\n"
        "    pass\n",
    )

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 0, check["output"]
    assert check["status"] == "passed"


def test_baselined_violation_passes_and_new_violation_in_same_file_fails(
    repo: StandardsRepo,
) -> None:
    repo.write("cygnus/legacy.py", "def legacy():\n    return 1\n")
    repo.write_baseline(
        [{"file": "cygnus/legacy.py", "line": 1, "rule": "free-function", "symbol": "legacy"}]
    )
    repo.init()
    repo.write(
        "cygnus/legacy.py",
        "def legacy():\n    return 1\n\n\ndef brand_new():\n    return 2\n",
    )

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 1
    assert "brand_new" in check["output"]
    assert "new violation: cygnus/legacy.py:5: free-function: brand_new" in check["output"]
    assert "free-function: legacy" not in check["output"]


def test_new_function_local_import_in_baselined_function_fails(
    repo: StandardsRepo,
) -> None:
    repo.write(
        "cygnus/legacy.py",
        "class Loader:\n"
        "    def load(self):\n"
        "        import json\n"
        "        return json\n",
    )
    repo.write_baseline(
        [
            {
                "file": "cygnus/legacy.py",
                "line": 3,
                "rule": "function-local-import",
                "symbol": "Loader.load:json",
            }
        ]
    )
    repo.init()
    repo.write(
        "cygnus/legacy.py",
        "class Loader:\n"
        "    def load(self):\n"
        "        import json\n"
        "        import sys\n"
        "        return json, sys\n",
    )

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 1
    assert "Loader.load:sys" in check["output"]
    assert "Loader.load:json" not in check["output"]


def test_new_baseline_entry_is_rejected(repo: StandardsRepo) -> None:
    repo.write("cygnus/legacy.py", "def legacy():\n    return 1\n")
    repo.write_baseline(
        [{"file": "cygnus/legacy.py", "line": 1, "rule": "free-function", "symbol": "legacy"}]
    )
    repo.init()
    repo.write(
        "cygnus/legacy.py",
        "def legacy():\n    return 1\n\n\ndef added():\n    return 2\n",
    )
    repo.write_baseline(
        [
            {"file": "cygnus/legacy.py", "line": 1, "rule": "free-function", "symbol": "legacy"},
            {"file": "cygnus/legacy.py", "line": 5, "rule": "free-function", "symbol": "added"},
        ]
    )

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 1
    assert "new baseline entry" in check["output"]
    assert "added" in check["output"]


def test_stale_baseline_entry_is_rejected(repo: StandardsRepo) -> None:
    repo.write("cygnus/legacy.py", "def legacy():\n    return 1\n")
    repo.write_baseline(
        [{"file": "cygnus/legacy.py", "line": 1, "rule": "free-function", "symbol": "legacy"}]
    )
    repo.init()
    repo.write("cygnus/legacy.py", "class Legacy:\n    pass\n")

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 1
    assert "stale baseline entry" in check["output"]
    assert "legacy" in check["output"]


def test_baseline_may_shrink(repo: StandardsRepo) -> None:
    repo.write(
        "cygnus/legacy.py",
        "def legacy():\n    return 1\n\n\ndef removed():\n    return 2\n",
    )
    repo.write_baseline(
        [
            {"file": "cygnus/legacy.py", "line": 1, "rule": "free-function", "symbol": "legacy"},
            {"file": "cygnus/legacy.py", "line": 5, "rule": "free-function", "symbol": "removed"},
        ]
    )
    repo.init()
    repo.write("cygnus/legacy.py", "def legacy():\n    return 1\n")
    repo.write_baseline(
        [{"file": "cygnus/legacy.py", "line": 1, "rule": "free-function", "symbol": "legacy"}]
    )

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 0, check["output"]
    assert check["status"] == "passed"


def test_unchanged_file_with_violations_is_not_scanned(repo: StandardsRepo) -> None:
    repo.write("cygnus/legacy.py", "def legacy():\n    return 1\n")
    repo.init()
    repo.write("cygnus/clean.py", "class Clean:\n    pass\n")

    result, check = repo.run_check("--base", "HEAD")

    assert result.returncode == 0, check["output"]
    assert check["status"] == "passed"


def test_ci_python_standards_job_diffs_against_the_pull_request_base() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "validate.yml").read_text(encoding="utf-8")
    )
    job = workflow["jobs"]["python-standards"]
    runs = [step.get("run", "") for step in job["steps"]]
    assert any(
        "--check python-standards" in command
        and "--base" in command
        and "github.event.pull_request.base.sha" in command
        for command in runs
    )
    checkouts = [
        step for step in job["steps"] if str(step.get("uses", "")).startswith("actions/checkout")
    ]
    assert checkouts
    assert checkouts[0].get("with", {}).get("fetch-depth") == 0


def test_repository_baseline_matches_current_sources() -> None:
    scanner = python_standards.SourceScanner()
    violations: list[python_standards.Violation] = []
    skipped = {".git", ".venv", "__pycache__", ".lake", "node_modules"}
    seen_packages: set[str] = set()
    for path in sorted(ROOT.rglob("*.py")):
        relative = path.relative_to(ROOT)
        if any(part in skipped for part in relative.parts):
            continue
        violations.extend(scanner.scan_file(ROOT, str(relative)))
        for violation in scanner.package_violations(ROOT, str(relative)):
            if violation.path not in seen_packages:
                seen_packages.add(violation.path)
                violations.append(violation)

    baseline = python_standards.Baseline.load(ROOT / BASELINE_RELATIVE)
    report = python_standards.StandardsEvaluator().evaluate(
        violations,
        baseline,
        None,
        [str(path.relative_to(ROOT)) for path in ROOT.rglob("*.py")],
    )

    assert not report.new_violations, [v.format() for v in report.new_violations]
    assert not report.stale_entries, [e.format() for e in report.stale_entries]

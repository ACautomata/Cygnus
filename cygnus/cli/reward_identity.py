"""Isolated reward pilot process for the validation facade."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest
from microscopium import CheckRunner, Manifest, SpecRegistry, SuiteResult, Verdict

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
REPORT = ROOT / "reports/reward-identity.json"
PROJECTS = {"cygnus": ROOT / "proofs"}
METHODS = ("brier_term", "compose")
TEST_FILE = "tests/reward/test_reward_identity.py"
TEST_CLASS = "TestRewardIdentity"


class RewardEvidence:
    """Record actual pytest node IDs, including setup skips and teardown errors."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, str]] = {}

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call" or not report.passed:
            self.records[report.nodeid] = {
                "status": report.outcome,
                "reason": report.longreprtext,
            }


def main() -> int:
    errors = []
    try:
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT
        )
        revision = git.stdout.strip()
        if git.returncode or not re.fullmatch(r"[0-9a-f]{40}", revision):
            errors.append(f"git rev-parse HEAD exited {git.returncode}: "
                          f"{git.stderr.strip() or 'invalid commit SHA'}")
            revision = None
    except OSError as error:
        revision = None
        errors.append(f"git: {error}")
    evidence = RewardEvidence()
    bindings = []
    suite = SuiteResult([])
    try:
        formula = import_module("cygnus.reward.formula").RewardFormula
        registry = SpecRegistry()
        for method in METHODS:
            registry.collect(getattr(formula, method))
        bindings = registry.bindings
    except Exception as error:
        errors.append(f"collection: {error}")

    tests = pytest.main(
        [
            "-q",
            f"{TEST_FILE}::{TEST_CLASS}::test_reward_binding_brier_term",
            f"{TEST_FILE}::{TEST_CLASS}::test_reward_binding_compose",
            f"{TEST_FILE}::{TEST_CLASS}::test_valid_reward_identity",
        ],
        plugins=[evidence],
    )
    manifest = Manifest.build(
        bindings,
        strict=True,
        required=[f"reward.{name}" for name in METHODS],
        required_functions=[f"cygnus.reward.formula.RewardFormula.{name}" for name in METHODS],
        projects=PROJECTS,
        evidence=evidence.records,
    )
    try:
        runner = CheckRunner(projects=PROJECTS, evidence=evidence.records)
        suite = runner.verify_all(bindings, force=True)
    except Exception as error:
        errors.append(f"proof: {error}")

    proofs = [result.verdict for _, result in suite.entries]
    # Two binding cases and one joint numeric comparison must actually run.
    if len(evidence.records) != len(METHODS) + 1:
        errors.append("expected two binding cases and one reward comparison")
    if any(not row["tests"] for row in manifest.relations):
        errors.append("reward relation declares no test evidence")
    passed = (
        not errors
        and manifest.passed
        and tests == 0
        and all(row["status"] == "passed" for row in evidence.records.values())
        and len(proofs) == len(METHODS)
        and all(verdict == Verdict.PASSED for verdict in proofs)
    )
    summary = {
        "passed": passed,
        "pytest_exit": int(tests),
        "proofs": proofs,
        "gaps": manifest.coverage["gaps"],
        "errors": errors,
    }
    report = {
        "schema_version": 1,
        "git_sha": revision,
        "python_version": sys.version,
        "pytest_version": pytest.__version__,
        "summary": summary,
        "tests": evidence.records,
        "manifest": manifest.to_dict(),
        "suite": json.loads(suite.to_json()),
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(REPORT, json.dumps(summary))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())

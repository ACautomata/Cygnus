"""Isolated proof and consistency evidence process for the validation facade."""

from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

from microscopium import CheckRunner, Manifest, SuiteResult, Verdict

from cygnus.cli.proof_bindings import ProofBindings
from cygnus.cli.proof_inventory import ProofInventory

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/reward-identity.json"
PROJECTS = {"cygnus": ROOT / "proofs"}
METHODS = ("brier_term", "compose")
TEST_FILE = "tests/reward/test_reward_identity.py"
TEST_CLASS = "TestRewardIdentity"


class RewardEvidence:
    """Record actual pytest node IDs, including setup skips and teardown errors."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, str]] = {}

    def pytest_runtest_logreport(self, report) -> None:
        if report.when == "call" or not report.passed:
            self.records[report.nodeid] = {
                "status": report.outcome,
                "reason": report.longreprtext,
            }


def main() -> int:
    # Archived manifests also import this module in a production-only environment.
    pytest = importlib.import_module("pytest")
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
        bindings = ProofBindings(ROOT).collect()
    except Exception as error:
        errors.append(f"collection: {error}")

    nodes = {test for binding in bindings if binding.relation for test in binding.relation.tests}
    pilot_nodes = {f"{TEST_FILE}::{TEST_CLASS}::test_reward_binding_{name}" for name in METHODS}
    tests = pytest.main(
        ["-q", *sorted(pilot_nodes | nodes)],
        plugins=[evidence],
    )
    # Match the strict manifest's exact node IDs, including parameter IDs.
    for node in sorted(nodes - evidence.records.keys()):
        evidence.records[node] = {"status": "missing", "reason": "No pytest result for declared test"}
        errors.append(f"missing test evidence: {node}")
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
    inventory = {"passed": False}
    try:
        inventory = ProofInventory(ROOT).report(manifest.relations)
    except Exception as error:
        errors.append(f"inventory: {error}")
    if not pilot_nodes.issubset(evidence.records):
        errors.append("expected both pilot contract checks")
    if len(manifest.relations) != len(bindings):
        errors.append("bindings require logical Lean modules and relation IDs")
    if any(not row["tests"] for row in manifest.relations):
        errors.append("relation declares no test evidence")
    passed = (
        not errors
        and inventory["passed"]
        and manifest.passed
        and tests == 0
        and all(row["status"] == "passed" for row in evidence.records.values())
        and len(proofs) == len(bindings)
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
        "inventory": inventory,
        "suite": json.loads(suite.to_json()),
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(REPORT, json.dumps(summary))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())

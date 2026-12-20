"""The PR-Agent workflow's clean-review gate, using its actual run block."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "pr-agent.yml"
HEAD_SHA = "20ee70dc53061baebcde070b32b514b92ac4a068"


class ReviewGate:
    """Execute the checked-in gate with one PR-Agent review result."""

    @staticmethod
    def evaluate(tmp_path: Path, review: str) -> dict:
        workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        step = workflow["jobs"]["clean-review-gate"]["steps"][0]
        script = (
            step["run"]
            .replace("'${{ needs.pr_agent_job.result }}'", "'success'")
            .replace("'${{ github.event.pull_request.number }}'", "'171'")
            .replace("'${{ github.event.pull_request.head.sha }}'", f"'{HEAD_SHA}'")
        )
        env = {
            **os.environ,
            "REVIEW": review,
            "HEAD_REPOSITORY": "ACautomata/Cygnus",
            "GITHUB_REPOSITORY": "ACautomata/Cygnus",
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        }
        result = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", script],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return json.loads((tmp_path / "review-gate.json").read_text(encoding="utf-8"))


@pytest.mark.skipif(shutil.which("jq") is None, reason="gate requires jq")
@pytest.mark.parametrize("risk_level", ["low", "Low"])
def test_clean_review_with_model_text_formatting_proceeds(tmp_path, risk_level):
    # Captured verbatim from the successful PR-Agent run for PR #171.
    review = json.dumps(
        {
            "estimated_effort_to_review_[1-5]": 1,
            "risk_level": risk_level,
            "relevant_tests": "No\n",
            "key_issues_to_review": [],
            "security_concerns": "No\n",
        }
    )

    gate = ReviewGate.evaluate(tmp_path, review)

    assert gate == {
        "version": 1,
        "proceed": True,
        "pr_number": 171,
        "head_sha": HEAD_SHA,
        "head_repository": "ACautomata/Cygnus",
    }


@pytest.mark.skipif(shutil.which("jq") is None, reason="gate requires jq")
@pytest.mark.parametrize(
    "review",
    [
        {
            "key_issues_to_review": [{"issue_header": "Regression"}],
            "security_concerns": "No\n",
            "risk_level": "low",
        },
        {
            "key_issues_to_review": [],
            "security_concerns": "Token permission is too broad\n",
            "risk_level": "low",
        },
        {
            "key_issues_to_review": [],
            "security_concerns": "No\n",
            "risk_level": "medium",
        },
        {
            "key_issues_to_review": [],
            "security_concerns": None,
            "risk_level": "low",
        },
    ],
    ids=["finding", "security", "risk", "missing-security"],
)
def test_findings_and_unusable_results_stay_blocked(tmp_path, review):
    gate = ReviewGate.evaluate(tmp_path, json.dumps(review))

    assert gate["proceed"] is False
    assert gate["pr_number"] == 171
    assert gate["head_sha"] == HEAD_SHA

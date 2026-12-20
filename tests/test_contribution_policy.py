"""Contribution policy: Git Flow branches, Conventional Commits, issue links.

The rule engine, the local Git hooks, the validation facade, and the
pull-request gateway are driven offline in temporary repositories.  GitHub
responses are recorded stand-ins; no test talks to the network or touches a
personal worktree.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
POLICY_DOC = ROOT / "docs" / "agents" / "contribution-policy.md"
WORKFLOW = ROOT / ".github" / "workflows" / "contribution.yml"

sys.path.insert(0, str(ROOT / "scripts"))

from contribution_policy import (  # noqa: E402
    BranchRule,
    ContributionPolicy,
    ContributionPolicyCheck,
    IssueRecord,
    IssueReferenceParser,
    PolicyError,
    PullRequestGate,
    SubjectRule,
)
from github_issue_gateway import IssueGateway, PullRequestPolicyRunner  # noqa: E402


@pytest.fixture(scope="module")
def policy() -> ContributionPolicy:
    return ContributionPolicy.load(ROOT)


class RecordedGitHub:
    """Stand-in for the gh CLI returning canned HTTP responses."""

    def __init__(self, responses: dict[str, tuple[int, dict]]) -> None:
        self.responses = responses
        self.requests: list[str] = []

    def request(self, path: str) -> tuple[int, dict]:
        self.requests.append(path)
        return self.responses.get(path, (404, {"message": "Not Found"}))


class HookDrill:
    """A real temporary repository with the checked-in hooks installed."""

    @staticmethod
    def git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            check=check,
        )

    @classmethod
    def build(cls, tmp_path: Path) -> Path:
        repo = tmp_path / "repo"
        (repo / "scripts").mkdir(parents=True)
        (repo / ".githooks").mkdir()
        (repo / "docs" / "agents").mkdir(parents=True)
        for name in ("contribution_policy.py", "check_support.py"):
            shutil.copy(ROOT / "scripts" / name, repo / "scripts" / name)
        for name in ("commit-msg", "pre-push"):
            target = repo / ".githooks" / name
            shutil.copy(ROOT / ".githooks" / name, target)
            target.chmod(target.stat().st_mode | stat.S_IEXEC)
        shutil.copy(POLICY_DOC, repo / "docs" / "agents" / POLICY_DOC.name)
        cls.git(repo, "init", "-q", "-b", "main")
        cls.git(repo, "config", "user.email", "test@example.com")
        cls.git(repo, "config", "user.name", "Test")
        cls.git(repo, "config", "core.hooksPath", ".githooks")
        (repo / "README.md").write_text("base\n")
        cls.git(repo, "add", "-A")
        cls.git(repo, "commit", "-q", "-m", "docs: base")
        return repo

    @classmethod
    def commit(cls, repo: Path, subject: str) -> subprocess.CompletedProcess:
        (repo / "file.txt").write_text(subject + "\n")
        cls.git(repo, "add", "file.txt")
        return cls.git(repo, "commit", "-q", "-m", subject, check=False)


@pytest.mark.parametrize(
    "subject",
    [
        "feat(reward): 双峰奖励——把置信度训练成判定型",
        "docs: add contribution policy",
        "fix(ci): accept clean output (#173)",
        "feat!: breaking change",
        "refactor(health): split service",
        "Merge branch 'ticket/174'",
        'Revert "docs: something"',
    ],
)
def test_valid_subjects(policy, subject):
    assert SubjectRule(policy).evaluate(subject).accepted


@pytest.mark.parametrize(
    "subject",
    ["WIP", "Feat: upper", "feat:x", "feat:", "Spec #154: work", "", "unknown: x"],
)
def test_invalid_subjects_explain_the_fix(policy, subject):
    verdict = SubjectRule(policy).evaluate(subject)
    assert not verdict.accepted
    assert "type" in verdict.message
    assert "feat(reward)" in verdict.message  # an actionable example


@pytest.mark.parametrize(
    "branch",
    [
        "main",
        "develop",
        "feature/174-contribution-policy",
        "feature/contribution-policy",
        "release/125-bimodal-reward",
        "hotfix/173-ci-gate",
        "ticket/174",
        "integration/spec-133",
        "docs/rlcr-accuracy-theorem-boundary",
        "feat/rubric-rlcr-st",
        "worktree-smooth-foraging-dolphin",
        "recovered/spec-133",
        "recovery/ticket-140",
    ],
)
def test_valid_branches(policy, branch):
    assert BranchRule(policy).evaluate(branch).accepted, branch


@pytest.mark.parametrize(
    "branch",
    [
        "Feature/X",
        "feature/",
        "feature/174-",
        "feature/174-Bad",
        "release//x",
        "random-branch",
        "bugfix/1-x",
        "HEAD",
        "ticket/abc",
    ],
)
def test_invalid_branches_explain_the_fix(policy, branch):
    verdict = BranchRule(policy).evaluate(branch)
    assert not verdict.accepted, branch
    assert "feature/174-contribution-policy" in verdict.message or "detached" in verdict.message


def test_reference_parser_distinguishes_closing_and_plain(policy):
    parser = IssueReferenceParser(policy)
    body = (
        "Closes #174 and Refs #125\n"
        "Part of #133\n"
        "Fixes ACautomata/other#9\n"
        "a bare #42 does not count\n"
        "```\nCloses #999 inside a code fence is an example, not a reference\n```\n"
        "inline `Closes #888` code span is also ignored\n"
    )
    refs = {(r.number, r.repository, r.closing) for r in parser.parse(body)}
    assert (174, "", True) in refs
    assert (125, "", False) in refs
    assert (133, "", False) in refs
    assert (9, "ACautomata/other", True) in refs
    assert all(number not in {42, 999, 888} for number, _, _ in refs)


class GateFixture:
    """Evaluate the pull-request gate with recorded issue metadata."""

    @staticmethod
    def evaluate(policy, base, body, records):
        return PullRequestGate(policy).evaluate(base, body, records)


_gate = GateFixture.evaluate


def test_main_requires_closing_or_part_of(policy):
    records = [IssueRecord(number=174, is_issue=True)]
    assert not _gate(policy, "main", "Refs #174", records).accepted
    assert _gate(policy, "main", "Closes #174", records).accepted
    assert _gate(policy, "main", "Part of #174", records).accepted


def test_reference_to_pull_request_is_rejected(policy):
    records = [IssueRecord(number=173, is_issue=False, state="closed")]
    verdict = _gate(policy, "main", "Closes #173", records)
    assert not verdict.accepted
    assert "pull request" in verdict.message


def test_missing_issue_is_rejected(policy):
    verdict = _gate(policy, "main", "Closes #999999", [])
    assert not verdict.accepted
    assert "no such issue" in verdict.message


def test_no_reference_is_rejected_with_guidance(policy):
    verdict = _gate(policy, "main", "no links here", [])
    assert not verdict.accepted
    assert "Closes #N" in verdict.message


def test_release_base_forbids_closing_its_own_experiment(policy):
    records = [
        IssueRecord(number=125, is_issue=True),
        IssueRecord(number=126, is_issue=True),
    ]
    verdict = _gate(policy, "release/125-bimodal", "Closes #125", records)
    assert not verdict.accepted
    assert "experiment" in verdict.message
    assert _gate(policy, "release/125-bimodal", "Refs #125", records).accepted
    assert _gate(
        policy, "release/125-bimodal", "Closes #126 and Refs #125", records
    ).accepted


def test_non_main_base_accepts_plain_reference(policy):
    records = [IssueRecord(number=174, is_issue=True)]
    assert _gate(policy, "integration/spec-133", "Refs #174", records).accepted


def test_gateway_marks_pull_requests_and_missing_numbers(policy):
    client = RecordedGitHub(
        {
            "repos/ACautomata/Cygnus/issues/174": (200, {"state": "open"}),
            "repos/ACautomata/Cygnus/issues/173": (
                200,
                {"state": "closed", "pull_request": {"url": "..."}},
            ),
        }
    )
    gateway = IssueGateway("ACautomata/Cygnus", client)
    references = IssueReferenceParser(policy).parse(
        "Closes #174 and Closes #173 and Refs #999999"
    )
    records = gateway.resolve_all(references)
    by_number = {record.number: record for record in records}
    assert by_number[174].is_issue
    assert not by_number[173].is_issue
    assert not by_number[999999].is_issue
    assert by_number[999999].state == "missing"


def test_policy_document_examples_satisfy_the_rules(policy):
    assert ContributionPolicyCheck.verify(policy) == []


def test_missing_policy_block_is_a_failure_not_a_skip(tmp_path):
    (tmp_path / "docs" / "agents").mkdir(parents=True)
    (tmp_path / "docs" / "agents" / "contribution-policy.md").write_text(
        "# policy\n\nno fenced block\n"
    )
    outcome = ContributionPolicyCheck(tmp_path).run()
    assert outcome.status == "failed"
    assert outcome.reason


def test_malformed_policy_block_is_a_failure(tmp_path):
    (tmp_path / "docs" / "agents").mkdir(parents=True)
    (tmp_path / "docs" / "agents" / "contribution-policy.md").write_text(
        "```json contribution-policy\n{not json}\n```\n"
    )
    assert ContributionPolicyCheck(tmp_path).run().status == "failed"


def test_missing_policy_document_is_a_failure(tmp_path):
    assert ContributionPolicyCheck(tmp_path).run().status == "failed"


def test_facade_registers_contribution_policy():
    result = subprocess.run(
        [
            sys.executable,
            "scripts/validate.py",
            "--scope",
            "full",
            "--check",
            "contribution-policy",
            "--json",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    payload = json.loads(result.stdout)
    assert result.returncode == 0, result.stderr
    assert payload["checks"][0]["name"] == "contribution-policy"
    assert payload["checks"][0]["status"] == "passed"


def test_commit_msg_hook_accepts_and_rejects_real_commits(tmp_path):
    repo = HookDrill.build(tmp_path)
    assert HookDrill.commit(repo, "docs: valid subject").returncode == 0
    bad = HookDrill.commit(repo, "wip no format")
    assert bad.returncode != 0
    assert "contribution-policy" in bad.stderr


def test_pre_push_hook_rejects_bad_branch_names(tmp_path):
    repo = HookDrill.build(tmp_path)
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    HookDrill.git(repo, "remote", "add", "origin", str(remote))

    HookDrill.git(repo, "checkout", "-q", "-b", "feature/174-good-name")
    good = HookDrill.git(repo, "push", "-q", "origin", "HEAD", check=False)
    assert good.returncode == 0, good.stderr

    HookDrill.git(repo, "checkout", "-q", "-b", "Bad_Name")
    bad = HookDrill.git(repo, "push", "-q", "origin", "HEAD", check=False)
    assert bad.returncode != 0
    assert "contribution-policy" in bad.stderr
    # The native escape hatch still works, and CI remains the backstop.
    override = HookDrill.git(
        repo, "push", "-q", "--no-verify", "origin", "HEAD", check=False
    )
    assert override.returncode == 0


def test_install_script_is_idempotent(tmp_path):
    repo = HookDrill.build(tmp_path)
    script = ROOT / "scripts" / "install_git_hooks.sh"
    for _ in range(2):
        result = subprocess.run(
            ["bash", str(script)],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
    assert (
        HookDrill.git(repo, "config", "--get", "core.hooksPath").stdout.strip()
        == ".githooks"
    )


def test_workflow_triggers_and_permissions():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    events = workflow[True]["pull_request"]["types"] if True in workflow else workflow["on"]["pull_request"]["types"]
    for event in ("opened", "synchronize", "reopened", "edited", "ready_for_review"):
        assert event in events
    assert workflow["permissions"]["contents"] == "read"
    assert workflow["permissions"]["issues"] == "read"
    job = workflow["jobs"]["contribution-policy"]
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    assert "github_issue_gateway.py" in commands
    assert "contribution-policy" in commands


def test_gateway_end_to_end_with_recorded_event(tmp_path, policy, monkeypatch):
    event = {
        "pull_request": {
            "number": 1,
            "title": "feat: add policy",
            "body": "Closes #174",
            "base": {"ref": "develop"},
            "head": {"ref": "feature/174-contribution-policy"},
        }
    }
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(event))
    summary = tmp_path / "summary.md"

    client = RecordedGitHub(
        {"repos/ACautomata/Cygnus/issues/174": (200, {"state": "open"})}
    )
    monkeypatch.setattr(
        "github_issue_gateway.IssueGateway",
        lambda repository: IssueGateway(repository, client),
    )
    runner = PullRequestPolicyRunner(ROOT, "ACautomata/Cygnus")
    assert runner.run(event_path, summary) == 0
    assert "PASS" in summary.read_text()

    event["pull_request"]["body"] = "no issue here"
    event_path.write_text(json.dumps(event))
    assert runner.run(event_path, summary) == 1


def test_pre_push_hook_allows_deleting_an_old_remote_branch(tmp_path):
    repo = HookDrill.build(tmp_path)
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    HookDrill.git(repo, "remote", "add", "origin", str(remote))
    HookDrill.git(repo, "checkout", "-q", "-b", "feature/174-good-name")
    # A delete line carries an all-zero local sha and no local ref; it must not
    # be validated as a new branch name.
    result = subprocess.run(
        ["bash", str(repo / ".githooks" / "pre-push"), "origin", str(remote)],
        input="(delete) "
        + "0" * 40
        + " refs/heads/old-branch "
        + "1" * 40
        + "\n",
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_cross_repository_reference_is_resolved_against_its_own_repo(policy):
    client = RecordedGitHub(
        {"repos/ACautomata/other/issues/9": (200, {"state": "open"})}
    )
    gateway = IssueGateway("ACautomata/Cygnus", client)
    references = IssueReferenceParser(policy).parse("Fixes ACautomata/other#9")
    records = gateway.resolve_all(references)
    assert client.requests == ["repos/ACautomata/other/issues/9"]
    assert records[0].is_issue
    assert records[0].repository == "ACautomata/other"


def test_main_rejects_feature_head(policy):
    records = [IssueRecord(number=174, is_issue=True)]
    verdict = PullRequestGate(policy).evaluate(
        "main", "Closes #174", records, head_branch="feature/174-x"
    )
    assert not verdict.accepted
    assert "main" in verdict.message and "develop" in verdict.message


def test_main_accepts_release_and_hotfix_heads(policy):
    records = [IssueRecord(number=174, is_issue=True)]
    for head in ("release/174-exp", "hotfix/174-fix"):
        assert PullRequestGate(policy).evaluate(
            "main", "Closes #174", records, head_branch=head
        ).accepted, head


def test_develop_rejects_non_topic_heads(policy):
    records = [IssueRecord(number=174, is_issue=True)]
    bad = PullRequestGate(policy).evaluate(
        "develop", "Closes #174", records, head_branch="main"
    )
    assert not bad.accepted
    for head in ("feature/174-x", "release/174-exp", "hotfix/174-fix"):
        assert PullRequestGate(policy).evaluate(
            "develop", "Closes #174", records, head_branch=head
        ).accepted, head


def test_develop_requires_closing_or_part_of(policy):
    records = [IssueRecord(number=174, is_issue=True)]
    assert not PullRequestGate(policy).evaluate(
        "develop", "Refs #174", records, head_branch="feature/174-x"
    ).accepted
    assert PullRequestGate(policy).evaluate(
        "develop", "Part of #174", records, head_branch="feature/174-x"
    ).accepted


def test_retired_ticket_and_integration_are_grandfathered_not_new(policy):
    # Existing ticket/integration branches still resolve (grandfathered), but
    # the model no longer lists them as a creation pattern.
    branch = BranchRule(policy)
    assert branch.evaluate("ticket/174").accepted
    assert branch.evaluate("integration/spec-133").accepted
    assert policy.coordinator_patterns == ()

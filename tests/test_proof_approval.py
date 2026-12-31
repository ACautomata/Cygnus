"""Exercise proof-review reports with the GitHub REST shapes from PR #256."""

import base64
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from tests.test_proof_ci import ProofWorkflow
from tests.test_proof_review import ROOT, PullRequest
from tests.test_validate import FacadeHarness

REPO = {"id": 1485665405, "full_name": "ACautomata/Cygnus"}
WORKFLOW = ".github/workflows/pr-agent.yml"
RUN_URL = "https://github.com/ACautomata/Cygnus/actions/runs/52293650083"
GATE_URL = RUN_URL + "/job/162236481061"


class ReviewedPull:
    def __init__(self, root, producer_edit=None):
        self.pull = PullRequest(root)
        workflow = self.pull.root / WORKFLOW
        workflow.parent.mkdir(parents=True)
        workflow.write_bytes((ROOT / WORKFLOW).read_bytes())
        self.pull.commit()
        self.pull.data["base"] = self.pull.revision()
        (root / "cygnus/cli/proof_review.py").write_text("# reviewed change\n")
        if producer_edit:
            (root / producer_edit).write_text("# changed producer\n")
        self.pull.commit()
        self.pull.data.update(number=256, body="Proof-review: gate.proof_review | "
                         "equivalent check | https://example.org/regression")
        self.pull.data["base"].update(repo=REPO.copy(), ref="develop")
        self.pull.data["head"].update(repo=REPO.copy(), ref="feature/240-proof-coverage")
        sha = self.pull.data["head"]["sha"]
        now = datetime.now(timezone.utc).replace(microsecond=0)
        self.run = {
            "id": 52293650083, "workflow_id": 443014161, "path": WORKFLOW,
            "event": "pull_request", "status": "completed", "conclusion": "success",
            "run_attempt": 1, "run_started_at": (now - timedelta(minutes=6)).isoformat(),
            "updated_at": now.isoformat(), "repository": REPO.copy(), "head_repository": REPO.copy(),
            "head_sha": sha, "head_branch": self.pull.data["head"]["ref"], "html_url": RUN_URL,
            "pull_requests": [{"number": 256, **{
                side: {"sha": self.pull.data[side]["sha"], "repo": {"id": REPO["id"]},
                       "ref": self.pull.data[side]["ref"]} for side in ("base", "head")
            }}],
        }
        self.artifact = {
            "id": 18049262300, "name": "pr-agent-review-gate-52293650083", "expired": False,
            "created_at": (now - timedelta(seconds=3)).isoformat(),
            "expires_at": (now + timedelta(hours=23)).isoformat(),
            "workflow_run": {"id": 52293650083, "head_sha": sha, "repository_id": REPO["id"],
                             "head_repository_id": REPO["id"], "head_branch": self.run["head_branch"]},
        }
        self.gate = {"version": 1, "proceed": True, "pr_number": 256,
                     "head_sha": sha, "head_repository": REPO["full_name"]}
        self.jobs = {"total_count": 2, "jobs": [
            self.job(162236481060, "PR Agent (GLM, Kimi fallback)", "PR Agent action step"),
            self.job(162236481061, "Validate clean structured review",
                     "Check findings and model risk", "Publish one-day review gate artifact"),
        ]}
        self.review = {"risk_level": "LOW", "security_concerns": "No\n", "relevant_tests": "Yes\n",
                       "key_issues_to_review": [], "ticket_compliance_check": ["private detail"]}
        self.publish()

    def job(self, job_id, name, *steps):
        success = {"status": "completed", "conclusion": "success"}
        return {**success, "name": name, "id": job_id, "html_url": f"{RUN_URL}/job/{job_id}",
                "workflow_name": "PR Agent", "run_id": self.run["id"], "run_attempt": 1,
                "head_sha": self.run["head_sha"], "started_at": self.run["run_started_at"],
                "completed_at": self.run["updated_at"],
                "steps": [success | {"name": step} for step in steps]}

    def log_lines(self, raw):
        # Runner metadata from the authenticated clean-review-gate job, abbreviated.
        return [
            "Complete job name: Validate clean structured review",
            "##[group]Run set -euo pipefail",
            f"\x1b[36;1m  --argjson pr_number '{self.pull.data['number']}' \\\x1b[0m",
            f"\x1b[36;1m  --arg head_sha '{self.run['head_sha']}' \\\x1b[0m",
            "shell: /usr/bin/bash -e {0}",
            "env:",
            "  REVIEW: " + raw,
            "  HEAD_REPOSITORY: ACautomata/Cygnus",
            "##[endgroup]",
            "##[group]Run actions/upload-artifact@v4",
            "with:",
            "  name: pr-agent-review-gate-52293650083",
            "  path: review-gate.json",
            "##[endgroup]",
            "Cleaning up orphan processes",
        ]

    def record(self, lines):
        stamp = self.artifact["created_at"].split("+")[0] + ".3138142Z"
        log = "".join(f"{stamp} {line}\n" for line in lines)
        self.pull.data["ci_review"]["review_log"] = base64.b64encode(log.encode("utf-8-sig")).decode()

    def publish(self, raw=None, **extra):
        data = BytesIO()
        with ZipFile(data, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("review-gate.json", raw or json.dumps(self.gate))
            for name, content in extra.items():
                archive.writestr(name, content)
        contents = data.getvalue()
        self.artifact.update(size_in_bytes=len(contents),
                             digest="sha256:" + hashlib.sha256(contents).hexdigest())
        self.pull.data["ci_review"] = {"run": self.run, "artifact": self.artifact, "jobs": self.jobs,
                                  "review_job_id": 162236481061,
                                  "archive": base64.b64encode(contents).decode()}
        self.record(self.log_lines(json.dumps(self.review)))

    def fetch(self, runs, *, artifacts=None, pages=None, current=None, rejected=False):
        directory = self.pull.root.parent
        pull = self.pull.data.copy()
        evidence = pull.pop("ci_review")
        del pull["reviews"]
        (directory / "event").write_text(json.dumps({"pull_request": pull}))
        (directory / "pull").write_text(json.dumps(pull | (current or {})))
        (directory / "reviews").write_text(json.dumps(pages or [[]]))
        (directory / "runs").write_text(json.dumps({"total_count": len(runs), "workflow_runs": runs}))
        (directory / "artifacts").write_text(json.dumps(artifacts or {
            "total_count": 1, "artifacts": [self.artifact]}))
        (directory / "archive").write_bytes(base64.b64decode(evidence.get("archive", "")))
        (directory / "jobs").write_text(json.dumps(self.jobs))
        (directory / "review.log").write_bytes(base64.b64decode(evidence.get("review_log", "")))
        # Stub only GitHub's transport. Run the actual checked-in shell, jq, and verifier.
        transport = """
        gh() {
          case "$*" in
            "api repos/ACautomata/Cygnus/pulls/256") cat pull ;;
            "api --paginate --slurp repos/ACautomata/Cygnus/pulls/256/reviews?per_page=100") cat reviews ;;
            "api repos/ACautomata/Cygnus/actions/workflows/443014161/runs?event=pull_request&head_sha=$HEAD_SHA&per_page=100") cat runs ;;
            "api repos/ACautomata/Cygnus/actions/runs/52293650083/artifacts") cat artifacts ;;
            "api repos/ACautomata/Cygnus/actions/artifacts/18049262300/zip") cat archive ;;
            "api repos/ACautomata/Cygnus/actions/runs/52293650083/attempts/1/jobs?per_page=100") cat jobs ;;
            "api --help") echo --allow-escape-sequences ;;
            "api --allow-escape-sequences repos/ACautomata/Cygnus/actions/jobs/162236481061/logs") cat review.log ;;
            *) echo "Unexpected request $*" >&2; return 1 ;;
          esac
        }
        : > sleeps
        sleep() { echo "$1" >> sleeps; }
        """
        command = ProofWorkflow().job("proof")["steps"][0]["run"]
        result = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", transport + command], cwd=directory,
            env={"PATH": os.environ["PATH"], "RUNNER_TEMP": str(directory),
                 "GITHUB_REPOSITORY": REPO["full_name"], "NUMBER": "256",
                 "GITHUB_EVENT_PATH": str(directory / "event"),
                 "HEAD_SHA": pull["head"]["sha"]},
            capture_output=True, text=True,
        )
        if rejected:
            assert result.returncode != 0
            assert "PR identity changed" in result.stderr
            assert not (directory / "pr.json").read_text()
            return
        assert result.returncode == 0, result.stderr
        self.pull.data = json.loads((directory / "pr.json").read_text())
        return (directory / "sleeps").read_text().splitlines()


class TestProofApproval(unittest.TestCase):
    def _reward_repo(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        return FacadeHarness().make_reward_repo(tmp_path)

    def test_structured_current_review_records_run_and_artifact(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        report = pr.pull.report(0)
        assert report["approved_by"] == []
        approval = report["approval"]
        assert approval["source"] == "pr_agent"
        assert approval["decision"] == "approved"
        assert approval["url"] == RUN_URL
        assert approval["artifact_id"] == 18049262300
        assert approval["digest"] == pr.artifact["digest"]
        for output in (pr.pull.log, pr.pull.markdown):
            assert "pr_agent" in output and "proceed=true" in output and RUN_URL in output

    def test_clean_medium_review_approves_proof_independently_of_deep_review(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        pr.gate["proceed"] = False
        pr.review.update(risk_level=" MeDiUm\n", security_concerns=" no\t", relevant_tests=" yES ")
        pr.publish()
        report = pr.pull.report(0)
        approval = report["approval"]
        assert approval["decision"] == "approved" and approval["deep_review_proceed"] is False
        assert approval["criteria"] == {"key_issue_count": 0, "risk_level": "medium",
                                        "security_concerns": "no", "relevant_tests": "yes"}
        assert approval["review_job_url"] == GATE_URL and "REVIEW" in approval["review_source"]
        for value in (GATE_URL, "REVIEW", "proceed=false", "key_issue_count=0",
                      "risk_level=medium", "security_concerns=no", "relevant_tests=yes"):
            assert value in pr.pull.markdown
        for output in (json.dumps(report), pr.pull.log, pr.pull.markdown):
            assert "private detail" not in output

    def test_diverged_base_only_changes_are_excluded_but_ci_must_match_event_base(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        fork = pr.pull.data["base"]["sha"]
        FacadeHarness().git(reward_repo, "checkout", "--detach", fork)
        source = reward_repo / "cygnus/reward/formula.py"
        source.write_text(source.read_text().replace('id="reward.compose"', 'id="reward.other"'))
        (reward_repo / "tests/conftest.py").write_text("# base fixture\n")
        (reward_repo / "tests/reward/test_reward_identity.py").unlink()
        (reward_repo / ".github/scripts/validate.py").write_text("# base gate\n")
        FacadeHarness().git(reward_repo, "add", ".")
        FacadeHarness().git(reward_repo, "commit", "-qm", "advance base")
        event_base = pr.pull.revision()["sha"]
        pr.pull.data["base"]["sha"] = event_base
        linked = pr.run["pull_requests"][0]["base"]
        linked["sha"] = event_base
        FacadeHarness().git(reward_repo, "checkout", "--detach", pr.pull.data["head"]["sha"])
        report = pr.pull.report(0)
        assert [row["id"] for row in report["changes"]] == ["gate.proof_review"]
        assert report["base"] == event_base and report["merge_base"] == fork
        assert event_base in pr.pull.markdown and fork in pr.pull.markdown
        assert report["approval"]["source"] == "pr_agent"
        linked["sha"] = fork
        assert pr.pull.report()["approval"]["diagnostic"] == "Review run differs from PR base"

    def test_proof_criteria_reject_negative_findings_even_if_deep_review_proceeds(self):
        for field, value, proceed in [
            ("relevant_tests", "No\n", True),
            ("risk_level", "HIGH", False),
            ("security_concerns", " Yes ", False),
            ("security_concerns", "private finding", False),
            ("key_issues_to_review", [{"issue_header": "private finding"}], False),
        ]:
            with self.subTest(field=field, value=value, proceed=proceed):
                reward_repo = self._reward_repo()
                pr = ReviewedPull(reward_repo)
                pr.gate["proceed"] = proceed
                pr.review[field] = value
                pr.publish()
                report = pr.pull.report()
                approval = report["approval"]
                assert approval["decision"] == "rejected"
                assert approval["deep_review_proceed"] is proceed
                assert RUN_URL in pr.pull.log and GATE_URL in pr.pull.markdown
                assert "private finding" not in json.dumps(report) + pr.pull.markdown + pr.pull.log

    def test_missing_artifact_blocks_even_clean_structured_review(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        del pr.pull.data["ci_review"]["artifact"]
        assert pr.pull.report()["approval"]["decision"] == "unavailable"

    def test_an_incomplete_or_mistyped_review_is_unavailable(self):
        for field, value in [
            ("key_issues_to_review", ""), ("key_issues_to_review", {}),
            ("risk_level", 1), ("relevant_tests", True), ("security_concerns", False),
            ("risk_level", None), ("relevant_tests", None), ("security_concerns", None),
            ("key_issues_to_review", None),
        ]:
            with self.subTest(field=field, value=value):
                reward_repo = self._reward_repo()
                pr = ReviewedPull(reward_repo)
                if value is None:
                    del pr.review[field]
                else:
                    pr.review[field] = value
                pr.publish()
                assert pr.pull.report()["approval"]["decision"] == "unavailable"

    def test_gate_requires_exact_typed_producer_fields(self):
        for fields in [
            {"proceed": "true"}, {"proceed": 1}, {"proceed": None},
            {"version": True}, {"version": 1.0}, {"version": 2},
            {"pr_number": 256.0}, {"pr_number": 257}, {"head_sha": "0" * 40},
            {"head_repository": "other/Cygnus"},
        ]:
            with self.subTest(fields=fields):
                reward_repo = self._reward_repo()
                pr = ReviewedPull(reward_repo)
                pr.gate.update(fields)
                pr.publish()
                assert pr.pull.report()["approval"]["decision"] == "unavailable"

    def test_only_a_completed_trusted_pull_request_run_can_approve(self):
        for fields in [
            {"event": "issue_comment"}, {"workflow_id": 99}, {"path": ".github/workflows/other.yml"},
            {"repository": REPO | {"id": 99}}, {"head_repository": REPO | {"full_name": "other/Cygnus"}},
            {"status": "in_progress"}, {"conclusion": "cancelled"}, {"run_attempt": 0},
            {"head_sha": "0" * 40}, {"pull_requests": []},
        ]:
            with self.subTest(fields=fields):
                reward_repo = self._reward_repo()
                pr = ReviewedPull(reward_repo)
                pr.run.update(fields)
                assert pr.pull.report()["approval"]["decision"] == "unavailable"

    def test_review_needs_both_successful_jobs_and_steps_on_this_attempt(self):
        for index, fields in [
            (0, {"conclusion": "skipped"}), (1, {"status": "in_progress"}),
            (0, {"steps": []}), (1, {"steps": [{"name": "Check findings and model risk",
                                                "status": "completed", "conclusion": "failure"}]}),
            (0, {"name": "Another agent"}), (1, {"name": "Another gate"}),
            (0, {"run_id": 52293650082}), (1, {"run_attempt": 2}),
            (0, {"head_sha": "0" * 40}), (1, {"id": 0}),
            (1, {"html_url": "https://example.org/untrusted"}),
        ]:
            with self.subTest(index=index, fields=fields):
                reward_repo = self._reward_repo()
                pr = ReviewedPull(reward_repo)
                pr.jobs["jobs"][index].update(fields)
                assert pr.pull.report()["approval"]["decision"] == "unavailable"

    def test_missing_ambiguous_or_unrelated_job_log_cannot_approve(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        evidence = pr.pull.data["ci_review"]
        evidence["review_job_id"] = 162236481060
        assert pr.pull.report()["approval"]["decision"] == "unavailable"
        evidence["review_job_id"] = 162236481061
        pr.jobs["total_count"] = 3
        assert pr.pull.report()["approval"]["decision"] == "unavailable"
        pr.jobs["jobs"].append(pr.jobs["jobs"][1])
        assert pr.pull.report()["approval"]["decision"] == "unavailable"
        del evidence["jobs"]
        assert pr.pull.report()["approval"]["decision"] == "unavailable"
        pr.pull.data["reviews"] = [pr.pull.approval()]
        assert pr.pull.report(0)["approval"]["source"] == "github_review"

    def test_comments_cannot_replace_the_missing_runner_input(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        del pr.pull.data["ci_review"]["review_log"]
        assert pr.pull.report()["approval"]["decision"] == "unavailable"
        pr.pull.data["reviews"] = [pr.pull.approval() | {"state": "COMMENTED", "body": json.dumps(pr.review)}]
        assert pr.pull.report()["approval"]["decision"] == "unavailable"

    def test_review_input_must_be_unique_complete_and_inside_the_runner_environment(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        lines = pr.log_lines(json.dumps(pr.review))
        env = lines.index("env:")
        for log in (lines[:env] + ["##[endgroup]"] + lines[env:],  # printed after script started
                    lines + ["  REVIEW: {}"], lines[:env + 2], lines[:-1], lines + ["x" * 1048576]):
            pr.record(log)
            assert pr.pull.report()["approval"]["decision"] == "unavailable"
        for raw in ("***", base64.b64encode("\n".join(lines).encode()).decode()):
            pr.pull.data["ci_review"]["review_log"] = raw
            assert pr.pull.report()["approval"]["decision"] == "unavailable"

    def test_review_json_cannot_be_ambiguous_or_malformed(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        review = json.dumps(pr.review)
        for raw in ('{"risk_level": "high", ' + review[1:], '{"extra": NaN, ' + review[1:],
                    review[:-1], "null", "[]"):
            pr.record(pr.log_lines(raw))
            assert pr.pull.report()["approval"]["decision"] == "unavailable"

    def test_log_must_match_repository_head_pr_run_and_job_time(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        lines = pr.log_lines(json.dumps(pr.review))
        for original in ("ACautomata/Cygnus", pr.run["head_sha"], "'256'", "52293650083"):
            pr.record([line.replace(original, "other") for line in lines])
            assert pr.pull.report()["approval"]["decision"] == "unavailable"
        pr.record(lines)
        pr.jobs["jobs"][1]["started_at"] = pr.run["updated_at"]
        assert pr.pull.report()["approval"]["decision"] == "unavailable"

    def test_run_must_be_associated_with_this_pull_base_head_and_repository(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        associated = pr.run["pull_requests"][0]
        for change in ({"number": 257}, {"head": associated["head"] | {"sha": "0" * 40}},
                       {"base": associated["base"] | {"sha": "0" * 40}}):
            pr.run["pull_requests"] = [associated | change]
            assert not pr.pull.report()["passed"]
        pr.run["pull_requests"] = [associated]
        pr.pull.data["head"]["repo"]["full_name"] = "fork/Cygnus"
        assert not pr.pull.report()["passed"]

    def test_artifact_must_be_current_and_authenticated(self):
        for fields in [
            {"name": "another-gate"}, {"id": 0}, {"expired": True},
            {"expires_at": "2021-01-01T00:00:00Z"}, {"digest": "sha256:" + "a" * 64},
            {"size_in_bytes": 1},
        ]:
            with self.subTest(fields=fields):
                reward_repo = self._reward_repo()
                pr = ReviewedPull(reward_repo)
                pr.artifact.update(fields)
                assert pr.pull.report()["approval"]["decision"] == "unavailable"

    def test_other_run_or_previous_attempt_artifacts_cannot_approve(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        owner = pr.artifact["workflow_run"]
        for field in ("id", "head_sha", "head_repository_id", "repository_id"):
            pr.artifact["workflow_run"] = owner | {field: 0}
            assert not pr.pull.report()["passed"]
        pr.artifact["workflow_run"] = owner
        pr.run.update(run_attempt=2, run_started_at=pr.run["updated_at"])
        assert not pr.pull.report()["passed"]
        pr.artifact["created_at"] = pr.run["updated_at"]
        assert not pr.pull.report()["passed"]
        for job in pr.jobs["jobs"]:
            job.update(run_attempt=2, started_at=pr.run["run_started_at"])
        pr.publish()
        assert pr.pull.report(0)["approval"]["run_attempt"] == 2

    def test_only_one_small_unambiguous_gate_is_accepted(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        pr.publish(**{"../extra": "untrusted"})
        assert not pr.pull.report()["passed"]
        assert not (reward_repo.parent / "extra").exists()
        gate = json.dumps(pr.gate)
        for raw in ('{"proceed": false, ' + gate[1:], " " * 20000 + gate, "not JSON", "[]", "null"):
            pr.publish(raw)
            assert pr.pull.report()["approval"]["decision"] == "unavailable"
        broken = b"not a zip"
        pr.pull.data["ci_review"]["archive"] = base64.b64encode(broken).decode()
        pr.artifact.update(size_in_bytes=len(broken), digest="sha256:" + hashlib.sha256(broken).hexdigest())
        assert pr.pull.report()["approval"]["decision"] == "unavailable"

    def test_producer_edits_require_an_independent_human(self):
        for path, gate_id in [
            (WORKFLOW, "gate.pr_agent_workflow"), (".pr_agent.toml", "gate.pr_agent_config"),
        ]:
            with self.subTest(path=path, gate_id=gate_id):
                reward_repo = self._reward_repo()
                pr = ReviewedPull(reward_repo, path)
                assert pr.pull.report()["unexplained"] == [gate_id]
                pr.pull.data["body"] += f"\nProof-review: {gate_id} | updated | https://example.org/evidence"
                assert "producer" in pr.pull.report()["approval"]["diagnostic"]
                pr.pull.data["reviews"] = [pr.pull.approval()]
                assert pr.pull.report(0)["approval"]["source"] == "github_review"

    def test_ci_cannot_waive_rationale_or_current_change_request(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        body = pr.pull.data["body"]
        pr.pull.data["body"] = ""
        assert pr.pull.report()["unexplained"] == ["gate.proof_review"]
        pr.pull.data["body"] = body
        pr.pull.data["reviews"] = [pr.pull.approval("NONE") | {"state": "CHANGES_REQUESTED"}]
        assert pr.pull.report(0)["approval"]["source"] == "pr_agent"
        pr.pull.data["reviews"] = [pr.pull.approval() | {"state": "CHANGES_REQUESTED"}]
        assert pr.pull.report()["approval"]["decision"] == "changes_requested"

    @unittest.skipIf(shutil.which("jq") is None, "Actions collector requires jq")
    def test_workflow_downloads_only_the_latest_relevant_review_after_validation(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        pr.artifact["archive_download_url"] = "https://example.org/untrusted"
        pr.fetch([pr.run, pr.run | {"id": 52293650081}])
        assert pr.pull.report(0)["approval"]["source"] == "pr_agent"

    @unittest.skipIf(shutil.which("jq") is None, "Actions collector requires jq")
    def test_base_branch_advance_preserves_the_event_diff_and_current_body(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        event_base = pr.pull.data["base"]["sha"]
        current = {"base": pr.pull.data["base"] | {"sha": "a" * 40}, "body": pr.pull.data["body"]}
        pr.pull.data["body"] = ""
        pr.fetch([pr.run], current=current)
        report = pr.pull.report(0)
        assert report["base"] == event_base
        assert [row["id"] for row in report["changes"]] == ["gate.proof_review"]
        assert report["approval"]["source"] == "pr_agent"
        pr.run["pull_requests"][0]["base"]["sha"] = current["base"]["sha"]
        pr.fetch([pr.run], current=current)
        assert pr.pull.report()["approval"]["diagnostic"] == "Review run differs from PR base"

    @unittest.skipIf(shutil.which("jq") is None, "Actions collector requires jq")
    def test_workflow_rejects_pr_retarget_or_changed_head_before_approval(self):
        for side, change in [
            ("base", {"ref": "main"}), ("base", {"repo": REPO | {"id": 99}}),
            ("base", {"repo": REPO | {"full_name": "other/Cygnus"}}),
            ("head", {"ref": "other"}), ("head", {"sha": "b" * 40}),
            ("head", {"repo": REPO | {"id": 99}}),
            ("head", {"repo": REPO | {"full_name": "other/Cygnus"}}),
        ]:
            with self.subTest(side=side, change=change):
                reward_repo = self._reward_repo()
                pr = ReviewedPull(reward_repo)
                approval = pr.pull.approval()
                pr.fetch([pr.run], pages=[[approval]], current={side: pr.pull.data[side] | change}, rejected=True)

    @unittest.skipIf(shutil.which("jq") is None, "Actions collector requires jq")
    def test_workflow_refuses_older_success_when_new_review_is_pending_or_failed(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        for status, waits in (("in_progress", 20), ("completed", 0), (None, 0)):
            newer = pr.run | {"id": 52293650084, "status": status,
                              "conclusion": "failure" if status == "completed" else None}
            assert pr.fetch([pr.run, newer]) == ["15"] * waits
            assert pr.pull.report()["approval"]["run_id"] == 52293650084

    @unittest.skipIf(shutil.which("jq") is None, "Actions collector requires jq")
    def test_optional_ci_failure_preserves_paginated_human_review(self):
        reward_repo = self._reward_repo()
        pr = ReviewedPull(reward_repo)
        assert pr.fetch([]) == []
        assert pr.pull.report()["approval"]["source"] == "pr_agent"
        pr.publish()
        approval = pr.pull.approval()
        assert pr.fetch([], pages=[[approval | {"state": "CHANGES_REQUESTED"}], [approval]]) == []
        assert pr.pull.report(0)["approval"]["source"] == "github_review"

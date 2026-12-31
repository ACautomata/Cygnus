"""CI proof jobs: pinned Lean toolchain, dependency cache, and failure visibility.

These tests read the checked-in workflow, ignore rules, and protocol document.
They never run Lean or contact GitHub; the coordinator collects real cold/warm
CI timings from the job summary after merge.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "validate.yml"
WORKSPACE_PROTOCOL = ROOT / "docs" / "agents" / "workspace-protocol.md"
IDENTITY_INPUTS = ("proofs/lean-toolchain", "proofs/lake-manifest.json")


class ProofWorkflow:
    """Read the checked-in proof jobs and their configuration."""

    def job(self, name: str) -> dict:
        workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        return workflow["jobs"][name]

    def run_steps(self, job: dict) -> list[str]:
        return [step.get("run", "") for step in job["steps"] if step.get("run")]

    def action_steps(self, job: dict, action: str) -> list[dict]:
        return [
            step
            for step in job["steps"]
            if str(step.get("uses", "")).startswith(action)
        ]

    def hash_files_inputs(self, key: str) -> list[str]:
        match = re.search(r"hashFiles\(([^)]*)\)", key)
        assert match, key
        return [item.strip().strip("'\"") for item in match.group(1).split(",")]


class ReviewTransport:
    """Serve REST responses to the workflow, without checking out PR code."""

    def __init__(self, directory: Path):
        self.directory = directory
        success = {"status": "completed", "conclusion": "success"}
        run = {"id": 52443514375, "run_attempt": 2, "head_sha": "a" * 40,
               "pull_requests": [{"number": 256}], **success}
        job = {"run_id": run["id"], "run_attempt": 2, "head_sha": run["head_sha"], **success}
        self.jobs = {"total_count": 2, "jobs": [
            {**job, "id": 162232112290, "name": "PR Agent (GLM, Kimi fallback)"},
            {**job, "id": 162236481061, "name": "Validate clean structured review",
             "steps": [{"name": "Check findings and model risk", **success}]},
        ]}
        (directory / "runs").write_text(json.dumps({"total_count": 1, "workflow_runs": [run]}))
        pull = {"number": 256, "head": {"sha": run["head_sha"]}}
        (directory / "event").write_text(json.dumps({"pull_request": pull}))
        (directory / "pull").write_text(json.dumps(pull))

    def collect(self, log: bytes) -> dict:
        (self.directory / "job-list").write_text(json.dumps(self.jobs))
        (self.directory / "gate-log").write_bytes(log)
        transport = """
        gh() {
          if [[ "$*" == */logs ]]; then echo "$*" >> requested-logs; fi
          case "$*" in
            "api --help") echo --allow-escape-sequences ;;
            "api repos/ACautomata/Cygnus/pulls/256") cat pull ;;
            "api --paginate --slurp repos/ACautomata/Cygnus/pulls/256/reviews?per_page=100")
              echo '[[{"id": 1}], [{"id": 2}]]' ;;
            "api repos/ACautomata/Cygnus/actions/workflows/443014161/runs?event=pull_request&head_sha=$HEAD_SHA&per_page=100") cat runs ;;
            "api repos/ACautomata/Cygnus/actions/runs/52443514375/artifacts")
              echo '{"total_count":1,"artifacts":[{"id":45,"expired":false,"size_in_bytes":3}]}' ;;
            "api repos/ACautomata/Cygnus/actions/artifacts/45/zip") printf zip ;;
            "api repos/ACautomata/Cygnus/actions/runs/52443514375/attempts/2/jobs?per_page=100") cat job-list ;;
            "api --allow-escape-sequences repos/ACautomata/Cygnus/actions/jobs/162236481061/logs")
              cat gate-log; [[ ! -e failed-download ]] ;;
            *) echo "Unexpected request $*" >&2; return 1 ;;
          esac
        }
        """
        result = subprocess.run(
            ["bash", "-c", transport + ProofWorkflow().job("proof")["steps"][0]["run"]],
            cwd=self.directory, capture_output=True,
            env={"PATH": os.environ["PATH"], "RUNNER_TEMP": str(self.directory),
                 "GITHUB_REPOSITORY": "ACautomata/Cygnus", "NUMBER": "256",
                 "GITHUB_EVENT_PATH": str(self.directory / "event"), "HEAD_SHA": "a" * 40},
        )
        assert result.returncode == 0 and not result.stdout and not result.stderr
        return json.loads((self.directory / "pr.json").read_text())


class TestProofCi(unittest.TestCase):
    def test_proof_job_installs_pinned_toolchain_from_repository(self):
        job = ProofWorkflow().job("proof-build")
        runs = "\n".join(ProofWorkflow().run_steps(job))

        assert "elan" in runs
        assert "lake update" not in runs
        assert "lake build" not in runs
        assert "lake exe cache get" not in runs

        install_steps = [
            step
            for step in job["steps"]
            if "elan" in step.get("run", "") and "toolchain install" in step.get("run", "")
        ]
        assert len(install_steps) == 1
        install = install_steps[0]
        command = install["run"]

        # The toolchain is read from proofs/lean-toolchain, never hardcoded.
        assert "v4.36.0" not in yaml.safe_dump(job)
        assert "lean-toolchain" in command
        assert install.get("working-directory") == "proofs"

        # `elan toolchain install` requires an explicit toolchain argument; it
        # must not be invoked bare (which fails with a missing <toolchain> error).
        install_lines = [
            line for line in command.splitlines() if "toolchain install" in line
        ]
        assert len(install_lines) == 1
        match = re.search(r"toolchain install\s+(\S+)\s*$", install_lines[0])
        assert match, install_lines[0]
        argument = match.group(1).strip("\"'")
        assert argument, install_lines[0]
        assert not re.fullmatch(r"v?\d+\.\d+\.\d+", argument), argument
        assert argument.startswith("$"), argument
        # The argument is a shell variable assigned from lean-toolchain in the step.
        variable = argument.lstrip("$")
        assert re.search(rf"(?m)^\s*{re.escape(variable)}\s*=.*lean-toolchain", command), (
            command
        )

    def test_proof_job_does_not_depend_on_personal_paths_or_runner_mathlib(self):
        dumped = yaml.safe_dump(ProofWorkflow().job("proof-build"))
        for forbidden in (
            "/Users/",
            "spec-154",
            "openbayes",
            "~/.cache/mathlib",
            "cp -al",
        ):
            assert forbidden not in dumped, forbidden

    def test_proof_job_cache_key_tracks_toolchain_and_manifest(self):
        job = ProofWorkflow().job("proof-build")
        restore = ProofWorkflow().action_steps(job, "actions/cache/restore@")
        save = ProofWorkflow().action_steps(job, "actions/cache/save@")
        assert len(restore) == 1
        assert len(save) == 1

        restore_key = restore[0]["with"]["key"]
        save_key = save[0]["with"]["key"]
        assert restore_key == save_key
        assert set(ProofWorkflow().hash_files_inputs(restore_key)) == set(IDENTITY_INPUTS)
        assert restore[0]["with"].get("restore-keys")
        assert "cygnus-lean" in restore[0]["with"]["path"]
        assert restore[0]["with"]["path"] == save[0]["with"]["path"]

    def test_proof_job_runs_the_shared_facade_command(self):
        job = ProofWorkflow().job("proof-build")
        runs = ProofWorkflow().run_steps(job)
        assert any(
            "uv run python .github/scripts/validate.py" in command
            and "--scope full" in command
            and "--check proof" in command
            for command in runs
        ), runs

    def test_proof_job_has_timeout_and_no_ai_model_or_secrets(self):
        job = ProofWorkflow().job("proof-build")
        timeout = job.get("timeout-minutes")
        assert isinstance(timeout, int) and timeout > 0

        dumped = yaml.safe_dump(job).lower()
        for forbidden in (
            "claude",
            "pr-agent",
            "secrets.",
            "api_key",
            "openai",
            "anthropic",
        ):
            assert forbidden not in dumped, forbidden

    def test_proof_cache_is_saved_only_after_successful_preparation(self):
        job = ProofWorkflow().job("proof-build")
        save = ProofWorkflow().action_steps(job, "actions/cache/save@")[0]
        condition = str(save.get("if", ""))
        assert "success()" in condition
        assert "always()" not in condition

        steps = job["steps"]
        proof_index = next(
            index
            for index, step in enumerate(steps)
            if "--check proof" in step.get("run", "")
        )
        save_index = steps.index(save)
        assert save_index > proof_index

    def test_proof_job_records_cold_and_warm_evidence_in_job_summary(self):
        job = ProofWorkflow().job("proof-build")
        summary_steps = [
            step for step in job["steps"] if "GITHUB_STEP_SUMMARY" in step.get("run", "")
        ]
        assert summary_steps
        summary = "\n".join(step["run"] for step in summary_steps)
        assert "cache-hit" in summary
        assert "elapsed" in summary
        assert summary_steps[0].get("if") == "always()"

        document = WORKSPACE_PROTOCOL.read_text(encoding="utf-8").lower()
        assert "cold" in document
        assert "warm" in document

    def test_build_outputs_and_dependency_caches_are_not_tracked(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        ignored = [
            "proofs/.lake/build/lib/lean/Frontier.olean",
            ".lake/build/lib/lean/x.olean",
            ".venv/bin/python",
            ".cache/cygnus-lean/entry/ready.json",
        ]
        # A prepared worktree links .lake/packages to the shared read-only cache.
        # Query ignore semantics in a plain temporary checkout instead of asking
        # Git to traverse that local symlink.
        checkout = tmp_path / "ignore-contract"
        checkout.mkdir()
        shutil.copy(ROOT / ".gitignore", checkout / ".gitignore")
        initialized = subprocess.run(
            ["git", "-C", str(checkout), "init", "-q"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert initialized.returncode == 0, initialized.stderr
        for relative in ignored:
            result = subprocess.run(
                ["git", "-C", str(checkout), "check-ignore", "-q", "--", relative],
                check=False,
            )
            assert result.returncode == 0, relative

        # Dependency packages are symlinked from the shared cache by prepare_proofs.py.
        # Git refuses to inspect a path beyond such a link, so check the same ignore
        # rule in a disposable directory owned by this worktree instead.
        with tempfile.TemporaryDirectory(prefix=".proof-cache-ignore-", dir=ROOT) as scratch:
            package_artifact = (
                Path(scratch) / "proofs" / ".lake" / "packages" / "mathlib" / ".lake" / "build"
            )
            package_artifact.mkdir(parents=True)
            artifact = package_artifact / "fake.olean"
            artifact.touch()
            relative = artifact.relative_to(ROOT).as_posix()
            result = subprocess.run(
                ["git", "-C", str(ROOT), "check-ignore", "-q", "--", relative],
                check=False,
            )
            assert result.returncode == 0, relative

        tracked = subprocess.run(
            [
                "git",
                "-C",
                str(ROOT),
                "ls-files",
                "proofs/.lake",
                ".lake",
                ".venv",
                ".cache",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert tracked.stdout.strip() == ""

    def test_review_token_is_used_first_on_a_fresh_runner_after_the_build(self):
        workflow = yaml.safe_load(WORKFLOW.read_text())
        build = workflow["jobs"]["proof-build"]
        gate = workflow["jobs"]["proof"]
        assert build.get("permissions", workflow["permissions"]) == {"contents": "read"}
        assert gate["permissions"] == {"contents": "read", "pull-requests": "read", "actions": "read"}
        assert gate["name"] == "proof" and gate["needs"] == "proof-build"
        assert build["runs-on"] == gate["runs-on"] == "ubuntu-latest"
        for job in (build, gate):
            checkout, = ProofWorkflow().action_steps(job, "actions/checkout@")
            assert checkout["with"]["persist-credentials"] is False
            assert checkout["with"]["ref"] == "${{ github.event.pull_request.head.sha }}"
            assert not job.get("continue-on-error")
            assert not any(step.get("continue-on-error") for step in job["steps"])
        collector, *later = gate["steps"]
        assert collector["env"]["GH_TOKEN"] == "${{ github.token }}"
        assert "gh api --paginate --slurp" in collector["run"]
        for scope in (workflow["env"], build, gate.get("env"), later):
            assert "GH_TOKEN" not in yaml.safe_dump(scope)
            assert "github.token" not in yaml.safe_dump(scope)

    def test_required_proof_check_rejects_every_unsuccessful_build_and_still_reviews(self):
        gate = ProofWorkflow().job("proof")
        # A skipped required check could allow a merge after a cancelled upstream job.
        assert gate["if"] == "always()"
        steps = gate["steps"]
        guard, = [
            step for step in steps
            if step.get("env", {}).get("BUILD_RESULT") == "${{ needs.proof-build.result }}"
        ]
        assert guard["if"] == "always()"
        for status in ("success", "failure", "skipped", "cancelled", ""):
            result = subprocess.run(
                ["bash", "-e", "-c", guard["run"]], env={"BUILD_RESULT": status}, check=False,
            )
            assert (result.returncode == 0) is (status == "success"), status
        # Record failure before PR code runs, then still collect the review report.
        upload, = ProofWorkflow().action_steps(gate, "actions/upload-artifact@")
        assert all(step["if"] == "${{ !cancelled() }}" for step in steps if step not in (guard, upload))
        checkout, = ProofWorkflow().action_steps(gate, "actions/checkout@")
        assert steps.index(guard) < steps.index(checkout)

    def test_pr_review_gate_refreshes_author_and_reviewer_evidence(self):
        workflow = yaml.safe_load(WORKFLOW.read_text())
        triggers = workflow.get("on", workflow.get(True))
        assert {"submitted", "edited", "dismissed"} <= set(triggers["pull_request_review"]["types"])
        assert {"opened", "edited", "synchronize", "reopened"} <= set(triggers["pull_request"]["types"])
        job = ProofWorkflow().job("proof")
        checkout, = ProofWorkflow().action_steps(job, "actions/checkout@")
        assert checkout["with"]["fetch-depth"] == 0
        commands = "\n".join(ProofWorkflow().run_steps(job))
        assert "gh api --paginate --slurp" in commands
        assert "cygnus.cli.proof_review --pr" in commands
        assert workflow["env"]["UV_LOCKED"] == "true"
        for name in ("proof-build", "python-tests"):
            runs = ProofWorkflow().run_steps(workflow["jobs"][name])
            assert "uv sync" in runs
            assert not any("uv pip install" in command for command in runs)

    @unittest.skipIf(shutil.which("jq") is None, "Actions collector requires jq")
    def test_collector_preserves_only_the_gate_log_as_opaque_bytes(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        transport = ReviewTransport(tmp_path)
        log = b"\x1b[0m$(touch unsafe)\n::warning::data\r\n" + b"x" * 300_000
        evidence = transport.collect(log)["ci_review"]
        assert evidence["jobs"] == transport.jobs
        assert evidence["review_job_id"] == 162236481061
        assert base64.b64decode(evidence["review_log"], validate=True) == log
        assert (tmp_path / "requested-logs").read_text().splitlines() == [
            "api --allow-escape-sequences repos/ACautomata/Cygnus/actions/jobs/162236481061/logs"
        ]
        assert not (tmp_path / "unsafe").exists()

    @unittest.skipIf(shutil.which("jq") is None, "Actions collector requires jq")
    def test_invalid_jobs_skip_log_download_and_preserve_human_reviews(self):
        for problem in [
            "partial", "duplicate", "ambiguous_id", "producer_failed", "wrong_attempt", "failed_step", "duplicate_step",
        ]:
            with self.subTest(problem=problem):
                tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
                transport = ReviewTransport(tmp_path)
                producer, gate = transport.jobs["jobs"]
                if problem == "partial":
                    transport.jobs["total_count"] = 3
                elif problem == "duplicate":
                    transport.jobs["total_count"] = 3
                    transport.jobs["jobs"].append(producer | {"id": 1})
                elif problem == "ambiguous_id":
                    gate["id"] = str(producer["id"])
                elif problem == "producer_failed":
                    producer["conclusion"] = "failure"
                elif problem == "wrong_attempt":
                    gate["run_attempt"] = 1
                elif problem == "failed_step":
                    gate["steps"][0]["conclusion"] = "failure"
                elif problem == "duplicate_step":
                    gate["steps"] *= 2
                pull = transport.collect(b"untrusted")
                assert not (tmp_path / "requested-logs").exists()
                assert pull["ci_review"] is None
                assert pull["reviews"] == [{"id": 1}, {"id": 2}]

    @unittest.skipIf(shutil.which("jq") is None, "Actions collector requires jq")
    def test_failed_empty_or_oversized_gate_download_keeps_human_reviews(self):
        for size, failed in [(0, False), (10, True), (1_048_577, False)]:
            with self.subTest(size=size, failed=failed):
                tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
                if failed:
                    (tmp_path / "failed-download").touch()
                pull = ReviewTransport(tmp_path).collect(b"x" * size)
                assert pull["ci_review"] is None
                assert pull["reviews"] == [{"id": 1}, {"id": 2}]

    def test_blocked_runs_retain_review_and_identity_summaries(self):
        for job, artifact in (("proof-build", "reward-identity"), ("proof", "proof-review")):
            upload, = ProofWorkflow().action_steps(ProofWorkflow().job(job), "actions/upload-artifact@")
            assert upload["if"] == "always()"
            assert upload["with"]["if-no-files-found"] == "error"
            assert upload["with"]["name"] == artifact
            assert set(upload["with"]["path"].splitlines()) == {
                f"reports/{artifact}.json", f"reports/{artifact}.md"
            }

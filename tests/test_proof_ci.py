"""CI proof job: pinned Lean toolchain, dependency cache, and failure visibility.

These tests read the checked-in workflow and ignore rules.
They never run Lean or contact GitHub; the coordinator collects real cold/warm
CI timings from the job summary after merge.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml
import unittest
import tempfile

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "validate.yml"
IDENTITY_INPUTS = ("proofs/lean-toolchain", "proofs/lake-manifest.json")


class ProofWorkflow:
    """Read the checked-in proof job and its cache configuration."""

    def job(self) -> dict:
        workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        return workflow["jobs"]["proof"]

    def run_steps(self, job: dict) -> list[str]:
        return [step.get("run", "") for step in job["steps"] if step.get("run")]

    def cache_steps(self, job: dict, action: str) -> list[dict]:
        return [
            step
            for step in job["steps"]
            if str(step.get("uses", "")).startswith(action)
        ]

    def hash_files_inputs(self, key: str) -> list[str]:
        match = re.search(r"hashFiles\(([^)]*)\)", key)
        assert match, key
        return [item.strip().strip("'\"") for item in match.group(1).split(",")]


class TestProofCi(unittest.TestCase):

    def _tmp_path(self):
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name).resolve()

    def test_proof_job_installs_pinned_toolchain_from_repository(self):
        job = ProofWorkflow().job()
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
        dumped = yaml.safe_dump(ProofWorkflow().job())
        for forbidden in (
            "/Users/",
            "spec-154",
            "openbayes",
            "~/.cache/mathlib",
            "cp -al",
        ):
            assert forbidden not in dumped, forbidden

    def test_proof_job_cache_key_tracks_toolchain_and_manifest(self):
        job = ProofWorkflow().job()
        restore = ProofWorkflow().cache_steps(job, "actions/cache/restore@")
        save = ProofWorkflow().cache_steps(job, "actions/cache/save@")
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
        job = ProofWorkflow().job()
        runs = ProofWorkflow().run_steps(job)
        assert any(
            "uv run python .github/scripts/validate.py" in command
            and "--scope full" in command
            and "--check proof" in command
            for command in runs
        ), runs

    def test_proof_job_has_timeout_and_no_ai_model_or_secrets(self):
        job = ProofWorkflow().job()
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
        job = ProofWorkflow().job()
        save = ProofWorkflow().cache_steps(job, "actions/cache/save@")[0]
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
        job = ProofWorkflow().job()
        summary_steps = [
            step for step in job["steps"] if "GITHUB_STEP_SUMMARY" in step.get("run", "")
        ]
        assert summary_steps
        summary = "\n".join(step["run"] for step in summary_steps)
        assert "cache-hit" in summary
        assert "elapsed" in summary
        assert summary_steps[0].get("if") == "always()"

    def test_build_outputs_and_dependency_caches_are_not_tracked(self):
        tmp_path = self._tmp_path()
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

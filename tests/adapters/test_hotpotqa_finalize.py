"""Post-run HotPotQA summaries and report never fail silently."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cygnus.adapters.hotpotqa_finalization import (
    HotpotQaCommandResult,
    HotpotQaPostprocessor,
)
import unittest
import tempfile

ROOT = Path(__file__).resolve().parents[2]
COMMAND_NAMES = {
    ("summarize", "reward-diagnostics"): "summarize_reward_diagnostics",
    ("summarize", "scoring-costs"): "summarize_scoring_costs",
    ("summarize", "deferred-scoring"): "summarize_deferred_scoring",
    ("report", "hotpotqa"): "report_hotpotqa_run",
}
STEP_NAMES = list(COMMAND_NAMES.values())


class FakePostprocessRunner:
    """Returns configured exit codes per command and records calls."""

    def __init__(self, results: dict[str, HotpotQaCommandResult] | None = None):
        self.results = results or {}
        self.calls: list[list[str]] = []
        self.exit_codes_seen: dict[str, str | None] = {}
        self.run_dir: Path | None = None

    def run(self, argv):
        self.calls.append(list(argv))
        name = COMMAND_NAMES[tuple(argv[3:5])]
        if self.run_dir is not None:
            exit_path = self.run_dir / "exit_code"
            self.exit_codes_seen[name] = (
                exit_path.read_text(encoding="utf-8").strip()
                if exit_path.is_file()
                else None
            )
        return self.results.get(
            name, HotpotQaCommandResult(returncode=0, output=f"{name} ok\n")
        )


class PostprocessFixture:
    """Builds a postprocessor and reads its observable status."""

    def postprocessor(
        self, tmp_path: Path, runner: FakePostprocessRunner
    ) -> HotpotQaPostprocessor:
        run_dir = tmp_path / "runs"
        run_dir.mkdir(exist_ok=True)
        runner.run_dir = run_dir
        return HotpotQaPostprocessor(
            run_dir=run_dir,
            python_executable="/usr/bin/python3",
            runner=runner,
        )

    def status(self, run_dir: Path) -> dict:
        return json.loads(
            (run_dir / "postprocess_status.json").read_text(encoding="utf-8")
        )

    def run_finalize_cli(
        self, run_dir: Path, training_exit_code: int
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable,
                "-m", "cygnus.cli", "train", "finalize-hotpotqa",
                str(run_dir),
                "--training-exit-code",
                str(training_exit_code),
            ],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )


class TestHotpotqaFinalize(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_postprocessing_success_records_all_steps_and_zero_exit(self):
        tmp_path = self._tmp_path
        runner = FakePostprocessRunner()
        processor = PostprocessFixture().postprocessor(tmp_path, runner)

        result = processor.process(training_exit_code=0)

        assert result == 0
        assert (processor.run_dir / "exit_code").read_text(encoding="utf-8").strip() == "0"
        status = PostprocessFixture().status(processor.run_dir)
        assert status["ok"] is True
        assert status["training_exit_code"] == 0
        assert status["postprocess_exit_code"] == 0
        assert status["final_exit_code"] == 0
        assert status["failed_steps"] == []
        assert [step["name"] for step in status["steps"]] == STEP_NAMES
        assert all(step["exit_code"] == 0 for step in status["steps"])
        assert [argv[:5] for argv in runner.calls] == [
            ["/usr/bin/python3", "-m", "cygnus.cli", *command]
            for command in COMMAND_NAMES
        ]
        assert runner.calls[-1][5:] == [str(processor.run_dir)]
        log = (processor.run_dir / "postprocess.log").read_text(encoding="utf-8")
        assert all(name in log for name in STEP_NAMES)

    def test_summary_failure_records_diagnostics_and_nonzero_exit(self):
        tmp_path = self._tmp_path
        runner = FakePostprocessRunner(
            {
                "summarize_scoring_costs": HotpotQaCommandResult(
                    returncode=1, output="Traceback ... metrics.jsonl missing\n"
                )
            }
        )
        processor = PostprocessFixture().postprocessor(tmp_path, runner)

        result = processor.process(training_exit_code=0)

        assert result == 1
        assert (processor.run_dir / "exit_code").read_text(encoding="utf-8").strip() == "1"
        status = PostprocessFixture().status(processor.run_dir)
        assert status["ok"] is False
        assert status["training_exit_code"] == 0
        assert status["postprocess_exit_code"] == 1
        assert status["final_exit_code"] == 1
        assert status["failed_steps"] == ["summarize_scoring_costs"]
        failures = status["failures"]
        assert len(failures) == 1
        assert failures[0]["name"] == "summarize_scoring_costs"
        assert "metrics.jsonl missing" in failures[0]["error_tail"]
        log = (processor.run_dir / "postprocess.log").read_text(encoding="utf-8")
        assert "metrics.jsonl missing" in log
        assert "summarize_scoring_costs" in log
        # The report still runs and already observes the non-zero final exit status.
        assert runner.exit_codes_seen["report_hotpotqa_run"] == "1"
        assert runner.exit_codes_seen["summarize_reward_diagnostics"] is None

    def test_report_failure_marks_postprocessing_failed_and_nonzero_exit(self):
        tmp_path = self._tmp_path
        runner = FakePostprocessRunner(
            {
                "report_hotpotqa_run": HotpotQaCommandResult(
                    returncode=1,
                    output="Traceback ... ImportError: cannot import name 'StrEnum'\n",
                )
            }
        )
        processor = PostprocessFixture().postprocessor(tmp_path, runner)

        result = processor.process(training_exit_code=0)

        assert result == 1
        assert (processor.run_dir / "exit_code").read_text(encoding="utf-8").strip() == "1"
        status = PostprocessFixture().status(processor.run_dir)
        assert status["ok"] is False
        assert status["failed_steps"] == ["report_hotpotqa_run"]
        assert "StrEnum" in status["failures"][0]["error_tail"]
        log = (processor.run_dir / "postprocess.log").read_text(encoding="utf-8")
        assert "StrEnum" in log
        assert "report_hotpotqa_run" in log

    def test_training_failure_status_is_preserved_when_postprocessing_succeeds(self):
        tmp_path = self._tmp_path
        runner = FakePostprocessRunner()
        processor = PostprocessFixture().postprocessor(tmp_path, runner)

        result = processor.process(training_exit_code=3)

        assert result == 0
        assert (processor.run_dir / "exit_code").read_text(encoding="utf-8").strip() == "3"
        status = PostprocessFixture().status(processor.run_dir)
        assert status["ok"] is True
        assert status["training_exit_code"] == 3
        assert status["postprocess_exit_code"] == 0
        assert status["final_exit_code"] == 3
        assert runner.exit_codes_seen["report_hotpotqa_run"] == "3"

    def test_training_failure_status_is_preserved_when_postprocessing_also_fails(self):
        tmp_path = self._tmp_path
        runner = FakePostprocessRunner(
            {
                "report_hotpotqa_run": HotpotQaCommandResult(
                    returncode=1, output="report crashed\n"
                )
            }
        )
        processor = PostprocessFixture().postprocessor(tmp_path, runner)

        result = processor.process(training_exit_code=3)

        assert result == 1
        assert (processor.run_dir / "exit_code").read_text(encoding="utf-8").strip() == "3"
        status = PostprocessFixture().status(processor.run_dir)
        assert status["ok"] is False
        assert status["training_exit_code"] == 3
        assert status["postprocess_exit_code"] == 1
        assert status["final_exit_code"] == 3

    def test_finalize_cli_fails_loudly_when_a_summary_cannot_be_generated(self):
        tmp_path = self._tmp_path
        run_dir = tmp_path / "runs"
        run_dir.mkdir()

        result = PostprocessFixture().run_finalize_cli(run_dir, 0)

        assert result.returncode == 1
        assert "summarize_scoring_costs" in result.stderr
        assert (run_dir / "exit_code").read_text(encoding="utf-8").strip() == "1"
        status = PostprocessFixture().status(run_dir)
        assert status["ok"] is False
        assert status["failed_steps"] == ["summarize_scoring_costs"]
        log = (run_dir / "postprocess.log").read_text(encoding="utf-8")
        assert "metrics.jsonl" in log
        assert (run_dir / "report.json").is_file()

    def test_finalize_cli_succeeds_when_summaries_and_report_run(self):
        tmp_path = self._tmp_path
        run_dir = tmp_path / "runs"
        run_dir.mkdir()
        (run_dir / "metrics.jsonl").write_text("", encoding="utf-8")

        result = PostprocessFixture().run_finalize_cli(run_dir, 0)

        assert result.returncode == 0, result.stderr
        assert (run_dir / "exit_code").read_text(encoding="utf-8").strip() == "0"
        status = PostprocessFixture().status(run_dir)
        assert status["ok"] is True
        assert status["failed_steps"] == []
        assert (run_dir / "reward_summary.json").is_file()
        assert (run_dir / "scoring_costs.json").is_file()
        assert (run_dir / "deferred_scoring_summary.json").is_file()
        assert (run_dir / "report.json").is_file()
        assert (run_dir / "report.md").is_file()

    def test_finalize_cli_preserves_nonzero_training_exit_code(self):
        tmp_path = self._tmp_path
        run_dir = tmp_path / "runs"
        run_dir.mkdir()
        (run_dir / "metrics.jsonl").write_text("", encoding="utf-8")

        result = PostprocessFixture().run_finalize_cli(run_dir, 2)

        assert result.returncode == 0
        assert (run_dir / "exit_code").read_text(encoding="utf-8").strip() == "2"
        status = PostprocessFixture().status(run_dir)
        assert status["training_exit_code"] == 2
        assert status["final_exit_code"] == 2
        assert status["ok"] is True

    def test_finalize_cli_rejects_a_missing_run_directory(self):
        tmp_path = self._tmp_path
        result = PostprocessFixture().run_finalize_cli(tmp_path / "missing", 0)

        assert result.returncode != 0
        assert "run" in result.stderr.lower()

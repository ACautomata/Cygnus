"""Tests for the paired-confidence summary assembler, renderer, and CLI."""


import json
from cygnus.adapters.datasets import DatasetSpec
from cygnus.adapters.eval import GenerationSettings, ModelSpec
from cygnus.adapters.paired_eval import PairedSummaryAssembler
from cygnus.adapters.paired_records import (
    ConfidencePairing,
    ConfidenceRecord,
    SolveSegmentRecord,
)
from cygnus.adapters.paired_report import PairedSummaryReport
from cygnus.cli.report_paired_confidence import PairedReportCommand
from cygnus.reward.confidence_paths import ConfidenceRequestPath
from cygnus.reward.model import ParseStatus
from tests.adapters.test_paired_eval import PairedEvaluationFixture
from tests.adapters.test_paired_eval import (
    DATASET,
    MODEL,
    PairedHarness,
    ScriptedResponseGenerator,
)
import unittest
import tempfile
from pathlib import Path
import io
from contextlib import redirect_stderr


class ReportFixtures:
    """Builds summary artifacts."""

    def run_full(self, tmp_path):
        harness = PairedHarness(tmp_path)
        harness.run(ScriptedResponseGenerator(PairedEvaluationFixture().full_script()))
        return harness


class TestPairedReport(unittest.TestCase):
    def _tmp_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name).resolve()

    def test_summary_assembler_counts_missing_pairs_without_fabricating(self):
        tmp_path = self._tmp_path()
        harness = ReportFixtures().run_full(tmp_path)
        solves = harness.solve_records()
        confidences = [
            record
            for record in harness.confidence_records()
            if not (
                record.example_id == "MATH-500:1"
                and record.request_path is ConfidenceRequestPath.USER_FOLLOWUP
            )
        ]
        pairs = ConfidencePairing().pair(solves, confidences)

        payload = PairedSummaryAssembler().build(
            pairs,
            models=[MODEL],
            datasets=[DATASET],
            settings=GenerationSettings(),
            resume=True,
        )

        report = payload["report"]
        assert report["pairing"]["total_solves"] == 2
        assert report["pairing"]["complete_pairs"] == 1
        assert report["pairing"]["missing_user_followup"] == 1
        assert report["pairing"]["missing_training_prompt"] == 0
        paired = {
            example["example_id"]: example
            for example in report["paired_examples"]
        }
        assert paired["MATH-500:1"]["complete"] is False
        assert paired["MATH-500:1"]["missing_paths"] == ["user_followup"]
        assert paired["MATH-500:1"]["delta_confidence"] is None
        bootstrap = report["bootstraps"][0]
        assert bootstrap["missing_user_followup_count"] == 1
        assert bootstrap["effective_rollout_count"] == 1

    def test_report_renders_provenance_paths_pairing_and_bootstrap(self):
        tmp_path = self._tmp_path()
        harness = ReportFixtures().run_full(tmp_path)
        report = PairedSummaryReport.load(harness.output_dir / "summary.json")

        markdown = report.render()

        assert "# Paired confidence evaluation report" in markdown
        assert "checkpoint `org/checkpoint-234`" in markdown
        assert "MATH-500 (id)" in markdown
        assert "training_prompt" in markdown
        assert "user_followup" in markdown
        assert "reflective-v2" in markdown
        assert "temperature=0.0" in markdown
        assert "seed=42" in markdown
        assert "| rubric-rlcr-st | training_prompt | MATH-500 | id | 2 | 2 |" in markdown
        assert "| rubric-rlcr-st | user_followup | MATH-500 | id | 2 | 2 |" in markdown
        assert "## ID/OOD partition averages" in markdown
        assert "## Pairing" in markdown
        assert "complete pairs: 2" in markdown
        assert "## Question-cluster paired bootstrap" in markdown
        assert "status: complete" in markdown
        assert "## Per-example paired differences" in markdown
        assert "MATH-500:0" in markdown

    def test_report_renders_insufficient_evidence_without_fabricated_intervals(self):
        tmp_path = self._tmp_path()
        harness = ReportFixtures().run_full(tmp_path)
        summary_path = harness.output_dir / "summary.json"
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        bootstrap = payload["report"]["bootstraps"][0]
        bootstrap["status"] = "insufficient_evidence"
        bootstrap["reason"] = "no_complete_pairs"
        for metric in bootstrap["metrics"].values():
            metric["observed"] = None
            metric["lower"] = None
            metric["upper"] = None
            metric["defined_count"] = 0
        summary_path.write_text(json.dumps(payload), encoding="utf-8")

        markdown = PairedSummaryReport.load(summary_path).render()

        assert "status: insufficient_evidence (no_complete_pairs)" in markdown
        assert "| brier | n/a | n/a | n/a | 0 |" in markdown

    def test_report_cli_writes_markdown_and_json_audit(self):
        tmp_path = self._tmp_path()
        harness = ReportFixtures().run_full(tmp_path)
        output = tmp_path / "paired-report.md"
        json_output = tmp_path / "paired-report.json"
        command = PairedReportCommand()

        exit_code = command.run(
            [
                "--summary",
                str(harness.output_dir / "summary.json"),
                "--output",
                str(output),
                "--json-output",
                str(json_output),
            ]
        )

        assert exit_code == 0
        assert "# Paired confidence evaluation report" in output.read_text(
            encoding="utf-8"
        )
        audit = json.loads(json_output.read_text(encoding="utf-8"))
        assert audit["metadata"]["models"][0]["model_id"] == "org/checkpoint-234"
        assert audit["report"]["bootstraps"][0]["status"] == "complete"

    def test_report_cli_rejects_an_invalid_summary_without_traceback(self):
        tmp_path = self._tmp_path()
        bad = tmp_path / "summary.json"
        bad.write_text(json.dumps({"metadata": {}}), encoding="utf-8")
        command = PairedReportCommand()

        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            exit_code = command.run(["--summary", str(bad)])

        assert exit_code == 2
        assert err_buf.getvalue().startswith("error: ")
        assert "Traceback" not in err_buf.getvalue()

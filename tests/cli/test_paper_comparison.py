import json
from pathlib import Path

import pytest

from cygnus.cli.compare_paper_eval import PaperComparisonCommand

from cygnus.adapters.paper_comparison import (
    EvaluationSummary,
    PaperComparison,
    PaperReference,
)
import unittest
import tempfile
import contextlib
import io
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "configs" / "eval" / "paper-reference.json"


class ComparisonFixtures:
    """Writes complete summary.json inputs at the public file boundary."""

    def write_results(self, tmp_path, extra_models=()):
        reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
        paths = {}
        for model_name in (*reference["models"], *extra_models):
            rows = [
                {
                    "model": model_name,
                    "dataset": dataset["name"],
                    "n": dataset["n"],
                    "accuracy": 0.5,
                    "auroc": 0.6,
                    "brier_score": 0.2,
                    "ece": 0.1,
                    "mean_confidence": 0.5,
                    "parse_failures": 0,
                    "reask_count": 0,
                    "judge_parse_failures": 0,
                }
                for dataset in reference["datasets"]
            ]
            averages = {
                "accuracy": 0.5,
                "auroc": 0.6,
                "brier_score": 0.2,
                "ece": 0.1,
            }
            payload = {
                "metadata": {
                    "models": [
                        {
                            "name": model_name,
                            "model_id": f"/checkpoints/{model_name}",
                            "prompt_name": "gen",
                            "confidence_source": "reask",
                        }
                    ],
                    "datasets": [
                        {
                            "name": dataset["name"],
                            "domain": dataset["domain"],
                            "limit": None,
                        }
                        for dataset in reference["datasets"]
                    ],
                },
                "results": rows,
                "summary": {
                    "models": [
                        {
                            "model": model_name,
                            "id_average": {"datasets": 3, **averages},
                            "ood_average": {"datasets": 5, **averages},
                        }
                    ]
                },
            }
            path = tmp_path / f"{model_name}.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            paths[model_name] = path
        return paths


class StreamCapture:
    """Capture Python-level stdout and stderr for TestCase assertions."""

    def __init__(self):
        self.out_buffer = io.StringIO()
        self.err_buffer = io.StringIO()
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(contextlib.redirect_stdout(self.out_buffer))
        self._stack.enter_context(contextlib.redirect_stderr(self.err_buffer))

    def close(self):
        self._stack.close()

    def readouterr(self):
        out = self.out_buffer.getvalue()
        err = self.err_buffer.getvalue()
        self.out_buffer.seek(0)
        self.out_buffer.truncate(0)
        self.err_buffer.seek(0)
        self.err_buffer.truncate(0)
        return SimpleNamespace(out=out, err=err)


class TestPaperComparison(unittest.TestCase):

    def _tmp_path(self):
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name).resolve()

    def _capsys(self):
        cap = StreamCapture()
        self.addCleanup(cap.close)
        return cap

    def test_comparison_command_writes_paper_and_cygnus_metrics_side_by_side(self):
        tmp_path = self._tmp_path()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path)
        output = tmp_path / "comparison.md"
        command = PaperComparisonCommand()

        exit_code = command.run(
            [
                "--reference",
                str(REFERENCE),
                "--result",
                f"RLCR-math={paths['RLCR-math']}",
                "--result",
                f"RLVR-math={paths['RLVR-math']}",
                "--output",
                str(output),
            ]
        )

        assert exit_code == 0
        table = output.read_text(encoding="utf-8")
        assert (
            "| RLCR-math | MATH-500 | 500 | 59.80 | 50.00 | 0.67 | "
            "0.6000 | 0.23 | 0.2000 | 0.12 | 0.1000 |"
        ) in table
        assert (
            "| RLCR-math | ID average (3 datasets) | — | 72.70 | 50.00 | "
            "0.67 | 0.6000 | 0.17 | 0.2000 | 0.10 | 0.1000 |"
        ) in table
        assert (
            "| RLVR-math | OOD average (5 datasets) | — | 52.50 | 50.00 | "
            "0.52 | 0.6000 | 0.49 | 0.2000 | 0.49 | 0.1000 |"
        ) in table
        assert table.count("| RLCR-math |") == 18
        assert table.count("| RLVR-math |") == 18

    def test_comparison_rejects_a_smoke_result_as_a_full_paper_result(self):
        tmp_path = self._tmp_path()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path)
        payload = json.loads(paths["RLCR-math"].read_text(encoding="utf-8"))
        payload["results"][0]["n"] = 20
        paths["RLCR-math"].write_text(json.dumps(payload), encoding="utf-8")
        command = PaperComparisonCommand()

        exit_code = command.run(
            [
                "--reference",
                str(REFERENCE),
                "--result",
                f"RLCR-math={paths['RLCR-math']}",
                "--result",
                f"RLVR-math={paths['RLVR-math']}",
            ]
        )

        assert exit_code != 0

    def test_comparison_rejects_a_missing_benchmark(self):
        tmp_path = self._tmp_path()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path)
        payload = json.loads(paths["RLVR-math"].read_text(encoding="utf-8"))
        payload["results"] = [
            row for row in payload["results"] if row["dataset"] != "GPQA"
        ]
        paths["RLVR-math"].write_text(json.dumps(payload), encoding="utf-8")
        command = PaperComparisonCommand()

        exit_code = command.run(
            [
                "--reference",
                str(REFERENCE),
                "--result",
                f"RLCR-math={paths['RLCR-math']}",
                "--result",
                f"RLVR-math={paths['RLVR-math']}",
            ]
        )

        assert exit_code != 0

    def test_comparison_rejects_a_result_whose_summary_model_disagrees_with_label(self):
        tmp_path = self._tmp_path()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path)
        payload = json.loads(paths["RLCR-math"].read_text(encoding="utf-8"))
        payload["summary"]["models"][0]["model"] = "RLVR-math"
        paths["RLCR-math"].write_text(json.dumps(payload), encoding="utf-8")
        command = PaperComparisonCommand()

        with pytest.raises(ValueError, match="RLCR-math.*summary.*model"):
            EvaluationSummary.load(paths["RLCR-math"], expected_model="RLCR-math")

    def test_comparison_rejects_a_row_model_that_disagrees_with_the_label(self):
        tmp_path = self._tmp_path()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path)
        payload = json.loads(paths["RLVR-math"].read_text(encoding="utf-8"))
        payload["results"][0]["model"] = "RLCR-math"
        paths["RLVR-math"].write_text(json.dumps(payload), encoding="utf-8")
        command = PaperComparisonCommand()

        with pytest.raises(ValueError, match="RLVR-math.*row model"):
            EvaluationSummary.load(paths["RLVR-math"], expected_model="RLVR-math")

    def test_comparison_rejects_an_unknown_model_instead_of_dropping_it(self):
        tmp_path = self._tmp_path()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path, extra_models=("unknown-model",))
        unknown = paths["unknown-model"]

        results = {
            "RLCR-math": EvaluationSummary.load(paths["RLCR-math"], "RLCR-math"),
            "RLVR-math": EvaluationSummary.load(paths["RLVR-math"], "RLVR-math"),
            "unknown-model": EvaluationSummary.load(unknown, "unknown-model"),
        }
        with pytest.raises(ValueError, match="unknown model.*unknown-model"):
            PaperComparison(PaperReference.load(REFERENCE)).render(results)

    def test_comparison_rejects_an_id_average_with_the_wrong_dataset_count(self):
        tmp_path = self._tmp_path()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path)
        payload = json.loads(paths["RLCR-math"].read_text(encoding="utf-8"))
        payload["summary"]["models"][0]["id_average"]["datasets"] = 2
        paths["RLCR-math"].write_text(json.dumps(payload), encoding="utf-8")
        command = PaperComparisonCommand()

        summary = EvaluationSummary.load(paths["RLCR-math"], "RLCR-math")
        with pytest.raises(ValueError, match="RLCR-math.*id_average.*expected 3.*found 2"):
            PaperComparison(PaperReference.load(REFERENCE)).render(
                {
                    "RLCR-math": summary,
                    "RLVR-math": EvaluationSummary.load(paths["RLVR-math"], "RLVR-math"),
                }
            )

    def test_comparison_rejects_a_null_ood_average(self):
        tmp_path = self._tmp_path()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path)
        payload = json.loads(paths["RLCR-math"].read_text(encoding="utf-8"))
        payload["summary"]["models"][0]["ood_average"] = None
        paths["RLCR-math"].write_text(json.dumps(payload), encoding="utf-8")
        command = PaperComparisonCommand()

        with pytest.raises(ValueError, match="RLCR-math.*ood_average"):
            EvaluationSummary.load(paths["RLCR-math"], "RLCR-math")

    def test_comparison_rejects_duplicate_dataset_rows(self):
        tmp_path = self._tmp_path()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path)
        payload = json.loads(paths["RLCR-math"].read_text(encoding="utf-8"))
        payload["results"].append(dict(payload["results"][0]))
        paths["RLCR-math"].write_text(json.dumps(payload), encoding="utf-8")
        command = PaperComparisonCommand()

        with pytest.raises(ValueError, match="RLCR-math.*duplicate.*MATH-500"):
            EvaluationSummary.load(paths["RLCR-math"], "RLCR-math")

    def test_comparison_rejects_an_average_that_disagrees_with_its_rows(self):
        tmp_path = self._tmp_path()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path)
        payload = json.loads(paths["RLCR-math"].read_text(encoding="utf-8"))
        payload["summary"]["models"][0]["id_average"]["accuracy"] = 0.99
        paths["RLCR-math"].write_text(json.dumps(payload), encoding="utf-8")
        command = PaperComparisonCommand()

        summary = EvaluationSummary.load(paths["RLCR-math"], "RLCR-math")
        with pytest.raises(ValueError, match="RLCR-math.*id_average.*accuracy"):
            PaperComparison(PaperReference.load(REFERENCE)).render(
                {
                    "RLCR-math": summary,
                    "RLVR-math": EvaluationSummary.load(paths["RLVR-math"], "RLVR-math"),
                }
            )

    def test_comparison_cli_prints_one_line_error_without_traceback(self):
        tmp_path = self._tmp_path()
        capsys = self._capsys()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path)
        broken = tmp_path / "broken.json"
        broken.write_text('{"results": [', encoding="utf-8")
        command = PaperComparisonCommand()

        exit_code = command.run(
            [
                "--reference", str(REFERENCE),
                "--result", f"RLCR-math={broken}",
                "--result", f"RLVR-math={paths['RLVR-math']}",
            ]
        )

        captured = capsys.readouterr()
        assert exit_code != 0
        assert captured.out == ""
        lines = captured.err.strip().splitlines()
        assert len(lines) == 1
        assert "broken.json" in lines[0]
        assert "Traceback" not in captured.err

    def test_comparison_cli_reports_a_missing_file_without_traceback(self):
        tmp_path = self._tmp_path()
        capsys = self._capsys()
        command = fixtures_command = PaperComparisonCommand()
        missing = tmp_path / "missing.json"

        exit_code = command.run(
            [
                "--reference", str(REFERENCE),
                "--result", f"RLCR-math={missing}",
                "--result", "RLVR-math=/also/missing.json",
            ]
        )

        captured = capsys.readouterr()
        assert exit_code != 0
        assert len(captured.err.strip().splitlines()) == 1
        assert "missing.json" in captured.err
        assert "Traceback" not in captured.err

    def test_comparison_lists_rubric_rlcr_beside_baselines_with_na_paper_numbers(self):
        tmp_path = self._tmp_path()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path, extra_models=("rubric-rlcr",))
        output = tmp_path / "comparison.md"
        command = PaperComparisonCommand()

        exit_code = command.run(
            [
                "--reference", str(REFERENCE),
                "--result", f"RLCR-math={paths['RLCR-math']}",
                "--result", f"RLVR-math={paths['RLVR-math']}",
                "--result", f"rubric-rlcr={paths['rubric-rlcr']}",
                "--output", str(output),
            ]
        )

        assert exit_code == 0
        table = output.read_text(encoding="utf-8")
        assert (
            "| rubric-rlcr | MATH-500 | 500 | n/a | 50.00 | n/a | 0.6000 | "
            "n/a | 0.2000 | n/a | 0.1000 |"
        ) in table
        assert (
            "| rubric-rlcr | ID average (3 datasets) | — | n/a | 50.00 | "
            "n/a | 0.6000 | n/a | 0.2000 | n/a | 0.1000 |"
        ) in table
        assert table.count("| rubric-rlcr |") == 18

    def test_comparison_prints_provenance_and_per_dataset_failure_counts(self):
        tmp_path = self._tmp_path()
        capsys = self._capsys()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path)
        payload = json.loads(paths["RLCR-math"].read_text(encoding="utf-8"))
        payload["metadata"]["generation"] = {
            "temperature": 0.0, "max_tokens": 4096, "seed": 42
        }
        payload["metadata"]["judge"] = {
            "model_id": "/models/Llama-3.1-8B-Instruct", "temperature": 0.0, "max_tokens": 20
        }
        payload["metadata"]["judge_base_url"] = "http://127.0.0.1:8007/v1"
        payload["metadata"]["judge_served_model"] = "llama-judge"
        payload["metadata"]["base_urls"] = ["http://127.0.0.1:8000/v1"]
        payload["results"][0]["parse_failures"] = 2
        payload["results"][0]["reask_count"] = 29
        payload["results"][0]["judge_parse_failures"] = 1
        paths["RLCR-math"].write_text(json.dumps(payload), encoding="utf-8")
        command = PaperComparisonCommand()

        exit_code = command.run(
            [
                "--reference", str(REFERENCE),
                "--result", f"RLCR-math={paths['RLCR-math']}",
                "--result", f"RLVR-math={paths['RLVR-math']}",
            ]
        )

        assert exit_code == 0
        table = capsys.readouterr().out
        assert "/checkpoints/RLCR-math" in table
        assert "Llama-3.1-8B-Instruct" in table
        assert "http://127.0.0.1:8007/v1" in table
        assert "temperature=0.0" in table
        assert "| RLCR-math | MATH-500 | 500 | 2 | 29 | 1 |" in table

    def test_comparison_cli_rejects_a_corrupt_reference_without_traceback(self):
        tmp_path = self._tmp_path()
        capsys = self._capsys()
        fixtures = ComparisonFixtures()
        paths = fixtures.write_results(tmp_path)
        bad_reference = tmp_path / "bad-reference.json"
        bad_reference.write_text('{"datasets": [', encoding="utf-8")
        command = PaperComparisonCommand()

        exit_code = command.run(
            [
                "--reference", str(bad_reference),
                "--result", f"RLCR-math={paths['RLCR-math']}",
                "--result", f"RLVR-math={paths['RLVR-math']}",
            ]
        )

        captured = capsys.readouterr()
        assert exit_code == 2
        assert len(captured.err.strip().splitlines()) == 1
        assert "bad-reference.json" in captured.err
        assert "Traceback" not in captured.err

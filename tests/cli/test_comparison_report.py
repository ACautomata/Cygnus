import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import pytest

from cygnus.adapters.comparison_report import (
    CrossStackComparisonReport,
    T10AcceptanceEvidence,
)
from cygnus.adapters.paper_comparison import EvaluationSummary, PaperReference
from cygnus.evaluation.protocol import ProtocolEvidence
from cygnus.cli.compare_paper_eval import PaperComparisonCommand


ROOT = Path(__file__).resolve().parents[2]
REFERENCE_PATH = ROOT / "configs" / "eval" / "paper-reference.json"


class CrossStackFixtures:
    """Writes full summaries and a T10 report.json at the file seam."""

    def __init__(self):
        self.reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))

    def write_summary(
        self,
        tmp_path: Path,
        model_name: str,
        run_name: str | None = None,
        checkpoint_step: int = 234,
        accuracy: float = 0.6,
        auroc: float = 0.7,
        brier_score: float = 0.2,
    ) -> Path:
        rows = [
            {
                "model": model_name,
                "dataset": dataset["name"],
                "n": dataset["n"],
                "accuracy": accuracy,
                "auroc": auroc,
                "brier_score": brier_score,
                "ece": 0.1,
                "mean_confidence": 0.5,
                "parse_failures": 0,
                "reask_count": 0,
                "judge_parse_failures": 0,
            }
            for dataset in self.reference["datasets"]
        ]
        averages = {
            "accuracy": accuracy,
            "auroc": auroc,
            "brier_score": brier_score,
            "ece": 0.1,
        }
        model_entry = {
            "name": model_name,
            "model_id": f"/checkpoints/{model_name}",
            "prompt_name": "tabc" if model_name == "RLCR-math" else "gen",
            "confidence_source": {
                "RLCR-math": "response",
                "RLVR-math": "reask",
                "rubric-rlcr": "rubric",
            }[model_name],
        }
        metadata = {
            "models": [model_entry],
            "datasets": [
                {
                    "name": dataset["name"],
                    "domain": dataset["domain"],
                    "limit": None,
                }
                for dataset in self.reference["datasets"]
            ],
            "generation": {
                "temperature": 0.0,
                "max_tokens": 4096,
                "max_model_len": 12288,
                "seed": 42,
            },
            "judge": {
                "model_id": "meta-llama/Llama-3.1-8B-Instruct",
                "temperature": 0.0,
                "max_tokens": 20,
                "seed": 42,
            },
        }
        if run_name is not None:
            metadata["training_run_name"] = run_name
            metadata["checkpoint_dir"] = (
                f"/mnt/checkpoints/{run_name}/global_step_{checkpoint_step}"
                "/actor/huggingface"
            )
            metadata["checkpoint_step"] = checkpoint_step
        payload = {
            "metadata": metadata,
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
        tmp_path.mkdir(parents=True, exist_ok=True)
        path = tmp_path / f"{model_name}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def write_three_summaries(self, tmp_path: Path):
        run_name = "rubric-rlcr-full-abc1234"
        return {
            "RLCR-math": EvaluationSummary.load(
                self.write_summary(tmp_path, "RLCR-math"), "RLCR-math"
            ),
            "RLVR-math": EvaluationSummary.load(
                self.write_summary(tmp_path, "RLVR-math"), "RLVR-math"
            ),
            "rubric-rlcr": EvaluationSummary.load(
                self.write_summary(
                    tmp_path, "rubric-rlcr", run_name=run_name
                ),
                "rubric-rlcr",
            ),
        }

    def write_t10_report(
        self,
        tmp_path: Path,
        run_name: str = "rubric-rlcr-full-abc1234",
        statuses: dict[str, str] | None = None,
        complete_evaluation: bool | None = None,
    ) -> T10AcceptanceEvidence:
        statuses = statuses or {
            "training": "PASS",
            "auroc": "PASS",
            "parse": "PASS",
        }
        evaluation_complete = (
            set(statuses.values()) == {"PASS"}
            if complete_evaluation is None
            else complete_evaluation
        )
        titles = {
            "training": "训练不崩，准确率和奖励上升",
            "auroc": "第 0 步和训练中 AUROC 不低于 0.6",
            "parse": "重问后解析失败不超过 1%",
        }
        payload = {
            "run_name": run_name,
            "experiment_mode": "full",
            "overall_status": (
                "FAIL"
                if "FAIL" in statuses.values()
                else "PASS"
                if set(statuses.values()) == {"PASS"} and evaluation_complete
                else "INCOMPLETE"
            ),
            "criteria": [
                {
                    "criterion_id": key,
                    "title": titles[key],
                    "status": status,
                    "evidence": f"{key} evidence",
                }
                for key, status in statuses.items()
            ],
            "evaluation": {
                "complete": evaluation_complete,
                "results": [],
                "errors": [],
            },
        }
        path = tmp_path / "report.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return T10AcceptanceEvidence.load(path)


class ProtocolEvidenceFixture:
    """Writes a legacy protocol evidence record bound to a summary's bytes."""

    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path

    def sha256(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def write(
        self,
        summary_path: Path,
        max_model_len: int = 12288,
        source_text: str | None = None,
        source_path: Path | None = None,
        name: str = "evidence.json",
    ) -> Path:
        if source_path is None:
            source_path = self.tmp_path / f"{name}.source"
            source_path.write_text(
                source_text
                if source_text is not None
                else f"MAX_MODEL_LEN={max_model_len}\n",
                encoding="utf-8",
            )
        payload = {
            "schema_version": 1,
            "summary_sha256": self.sha256(summary_path),
            "max_model_len": max_model_len,
            "source": str(source_path),
            "source_sha256": self.sha256(source_path),
        }
        path = self.tmp_path / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path


class ComparisonReportScenario:
    def write_three_without_protocol_field(self, tmp_path, fixtures, field):
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        for name, path in paths.items():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if field == "max_model_len":
                del payload["metadata"]["generation"]["max_model_len"]
            elif field == "judge":
                del payload["metadata"]["judge"]
            path.write_text(json.dumps(payload), encoding="utf-8")
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        return paths, results


scenario = ComparisonReportScenario()


class Math500DiagnosticsFixture:
    """Writes the frozen T8 MATH-500 audit artifacts for diagnosis tests."""

    def write(
        self,
        directory: Path,
        stored_accuracy: float = 0.6,
        recomputed_accuracy: float = 0.6,
        label_differences: int = 0,
        cygnus_ge_20: int = 5,
        cygnus_ge_8: int = 12,
    ) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        for model in ("RLCR", "RLVR"):
            payload = {
                "summary": {
                    "model": model,
                    "n": 500,
                    "stored_accuracy": stored_accuracy,
                    "recomputed_accuracy": recomputed_accuracy,
                    "label_differences": label_differences,
                    "verification_errors": 0,
                },
                "differences": [],
                "errors": [],
            }
            (directory / f"math500-{model}-cygnus-rejudge.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
        degeneracy = {
            "definition": "maximum consecutive identical regex word tokens",
            "results": [
                {
                    "model": "upstream-RLCR",
                    "n": 500,
                    "consecutive_word_run_ge_8": 3,
                    "consecutive_word_run_ge_20": 0,
                    "max_consecutive_word_run": 13,
                },
                {
                    "model": "cygnus-RLCR",
                    "n": 500,
                    "consecutive_word_run_ge_8": cygnus_ge_8,
                    "consecutive_word_run_ge_20": cygnus_ge_20,
                    "max_consecutive_word_run": 900,
                },
            ],
        }
        (directory / "math500-generation-degeneracy-audit.json").write_text(
            json.dumps(degeneracy), encoding="utf-8"
        )
        return directory


class TestComparisonReport(unittest.TestCase):
    def _tmp_path(self) -> Path:
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_t11_report_marks_cross_stack_scope_and_records_model_provenance(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        results = fixtures.write_three_summaries(tmp_path)
        t10_report = fixtures.write_t10_report(tmp_path)

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        markdown = report.render(results, t10_report)

        assert "跨训练栈比较，不是同栈对照" in markdown
        assert "同栈对照未运行" in markdown
        assert "rubric-rlcr-full-abc1234" in markdown
        assert "234" in markdown
        assert "/checkpoints/RLCR-math" in markdown
        assert "上游发布的 checkpoint" in markdown
        assert "本框架训练" in markdown

    def test_t11_report_rejects_rubric_summary_bound_to_another_training_run(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        results = fixtures.write_three_summaries(tmp_path)
        t10_report = fixtures.write_t10_report(
            tmp_path, run_name="rubric-rlcr-full-different"
        )

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        with pytest.raises(ValueError, match="training_run_name.*does not match"):
            report.render(results, t10_report)

    def test_t11_report_rejects_rubric_summary_without_rubric_confidence_source(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        payload = json.loads(paths["rubric-rlcr"].read_text(encoding="utf-8"))
        payload["metadata"]["models"][0]["confidence_source"] = "reask"
        paths["rubric-rlcr"].write_text(json.dumps(payload), encoding="utf-8")
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        t10_report = fixtures.write_t10_report(tmp_path)

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        with pytest.raises(ValueError, match="rubric-rlcr.*confidence_source"):
            report.render(results, t10_report)

    def test_t11_report_shows_pipeline_validation_deltas_and_three_criteria(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        results = fixtures.write_three_summaries(tmp_path)
        t10_report = fixtures.write_t10_report(
            tmp_path, statuses={"training": "PASS", "auroc": "FAIL", "parse": "PASS"}
        )

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        markdown = report.render(results, t10_report)

        assert "## 管线校验：本框架 vs 论文 Table 1(b)" in markdown
        # RLCR-math paper ID average: Acc 72.7%, AUROC 0.67; measured: 60.00%, 0.7000
        assert "| RLCR-math | ID average | 72.70 | 60.00 | -12.70 | 0.67 | 0.7000 | +0.0300 |" in markdown
        # RLVR-math paper OOD average: Acc 52.5%, AUROC 0.52; measured: 60.00%, 0.7000
        assert "| RLVR-math | OOD average | 52.50 | 60.00 | +7.50 | 0.52 | 0.7000 | +0.1800 |" in markdown
        assert "## T10 主实验三条成立判据" in markdown
        assert "| auroc | 第 0 步和训练中 AUROC 不低于 0.6 | FAIL |" in markdown
        assert "AUROC" in markdown

    def test_hypothesis_is_supported_when_t10_passes_and_rubric_beats_upstream_rlcr(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
                auroc=0.7 if name == "rubric-rlcr" else 0.6,
                brier_score=0.15 if name == "rubric-rlcr" else 0.2,
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        t10_report = fixtures.write_t10_report(tmp_path)

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        audit = report.as_dict(results, t10_report)
        markdown = report.render(results, t10_report)

        assert audit["hypothesis_verdict"] == "SUPPORTED"
        assert audit["same_stack_control_run"] is False
        assert "跨训练栈比较，不是同栈对照" in audit["comparison_scope"]
        assert "## Spec 假设结论" in markdown
        assert "**成立（SUPPORTED）**" in markdown
        # RLCR-math ID AUROC 0.6000 < rubric-rlcr 0.7000; Brier 0.1500 < 0.2000
        assert audit["calibration_evidence"]["id"]["auroc"]["delta"] == pytest.approx(0.1)
        assert audit["calibration_evidence"]["id"]["auroc"]["beats_upstream_rlcr"] is True
        assert audit["calibration_evidence"]["id"]["brier_score"]["beats_upstream_rlcr"] is True

    def test_hypothesis_is_refuted_when_a_t10_criterion_fails(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        results = fixtures.write_three_summaries(tmp_path)
        t10_report = fixtures.write_t10_report(
            tmp_path, statuses={"training": "PASS", "auroc": "FAIL", "parse": "PASS"}
        )

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        audit = report.as_dict(results, t10_report)
        markdown = report.render(results, t10_report)

        assert audit["hypothesis_verdict"] == "REFUTED"
        assert "**不成立（REFUTED）**" in markdown
        assert "auroc" in " ".join(audit["hypothesis_reasons"])

    def test_hypothesis_is_refuted_when_rubric_calibration_is_no_better_than_rlcr(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        results = fixtures.write_three_summaries(tmp_path)
        # Give rubric-rlcr worse AUROC and Brier than upstream RLCR-math (0.6 / 0.2)
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
                auroc=0.5 if name == "rubric-rlcr" else 0.6,
                accuracy=0.4 if name == "rubric-rlcr" else 0.6,
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        t10_report = fixtures.write_t10_report(tmp_path)

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        audit = report.as_dict(results, t10_report)
        markdown = report.render(results, t10_report)

        assert audit["hypothesis_verdict"] == "REFUTED"
        assert "校准" in " ".join(audit["hypothesis_reasons"])
        assert "**不成立（REFUTED）**" in markdown

    def test_hypothesis_is_insufficient_data_when_calibration_metrics_are_undefined(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        payload = json.loads(paths["rubric-rlcr"].read_text(encoding="utf-8"))
        payload["summary"]["models"][0]["id_average"]["auroc"] = None
        for row in payload["results"]:
            if row["dataset"] in ("MATH-500", "Big-Math-Digits", "GSM8K"):
                row["auroc"] = None
        paths["rubric-rlcr"].write_text(json.dumps(payload), encoding="utf-8")
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        t10_report = fixtures.write_t10_report(
            tmp_path, statuses={"training": "INCOMPLETE", "auroc": "PASS", "parse": "PASS"}
        )

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        audit = report.as_dict(results, t10_report)
        markdown = report.render(results, t10_report)

        assert audit["hypothesis_verdict"] == "INSUFFICIENT_DATA"
        assert "**数据不足（INSUFFICIENT_DATA）**" in markdown
        assert "同栈对照未运行" in markdown

    def test_cli_generates_t11_markdown_and_json_when_t10_report_is_provided(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        t10 = fixtures.write_t10_report(tmp_path)
        output = tmp_path / "t11.md"
        json_output = tmp_path / "t11.json"

        exit_code = PaperComparisonCommand().run(
            [
                "--reference", str(REFERENCE_PATH),
                "--result", f"RLCR-math={paths['RLCR-math']}",
                "--result", f"RLVR-math={paths['RLVR-math']}",
                "--result", f"rubric-rlcr={paths['rubric-rlcr']}",
                "--t10-report", str(t10.source_path),
                "--output", str(output),
                "--json-output", str(json_output),
            ]
        )

        assert exit_code == 0
        markdown = output.read_text(encoding="utf-8")
        assert "# T11 rubric-rlcr 跨训练栈对照报告" in markdown
        assert "跨训练栈比较，不是同栈对照" in markdown
        audit = json.loads(json_output.read_text(encoding="utf-8"))
        assert audit["t10_run_name"] == "rubric-rlcr-full-abc1234"
        assert audit["same_stack_control_run"] is False

    def test_cli_require_final_fails_cleanly_without_t10_report(self):
        tmp_path = self._tmp_path()
        _stdout, _stderr = StringIO(), StringIO()
        with redirect_stdout(_stdout), redirect_stderr(_stderr):
            fixtures = CrossStackFixtures()
            paths = {
                name: fixtures.write_summary(
                    tmp_path,
                    name,
                    run_name=(
                        "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                    ),
                )
                for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
            }

            exit_code = PaperComparisonCommand().run(
                [
                    "--reference", str(REFERENCE_PATH),
                    "--result", f"RLCR-math={paths['RLCR-math']}",
                    "--result", f"RLVR-math={paths['RLVR-math']}",
                    "--result", f"rubric-rlcr={paths['rubric-rlcr']}",
                    "--require-final",
                ]
            )

            assert exit_code == 2
            assert _stdout.getvalue() == ""
            assert "--t10-report" in _stderr.getvalue()
            assert "Traceback" not in _stderr.getvalue()

    def test_t10_evidence_rejects_report_missing_required_criteria(self):
        tmp_path = self._tmp_path()
        broken = tmp_path / "report.json"
        broken.write_text(
            json.dumps(
                {
                    "run_name": "rubric-rlcr-full-abc1234",
                    "experiment_mode": "full",
                    "criteria": [
                        {"criterion_id": "training", "status": "PASS"}
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="missing criteria.*auroc.*parse"):
            T10AcceptanceEvidence.load(broken)

    def test_cli_t11_rejects_torn_t10_report_without_traceback(self):
        tmp_path = self._tmp_path()
        _stdout, _stderr = StringIO(), StringIO()
        with redirect_stdout(_stdout), redirect_stderr(_stderr):
            fixtures = CrossStackFixtures()
            paths = {
                name: fixtures.write_summary(
                    tmp_path,
                    name,
                    run_name=(
                        "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                    ),
                )
                for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
            }
            torn = tmp_path / "torn-report.json"
            torn.write_text('{"run_name":', encoding="utf-8")

            exit_code = PaperComparisonCommand().run(
                [
                    "--reference", str(REFERENCE_PATH),
                    "--result", f"RLCR-math={paths['RLCR-math']}",
                    "--result", f"RLVR-math={paths['RLVR-math']}",
                    "--result", f"rubric-rlcr={paths['rubric-rlcr']}",
                    "--t10-report", str(torn),
                    "--require-final",
                ]
            )

            assert exit_code == 2
            assert "torn-report.json" in _stderr.getvalue()
            assert "Traceback" not in _stderr.getvalue()

    def test_hypothesis_is_supported_not_refuted_when_calibration_ties_upstream_rlcr(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        results = fixtures.write_three_summaries(tmp_path)
        t10_report = fixtures.write_t10_report(tmp_path)

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        audit = report.as_dict(results, t10_report)
        markdown = report.render(results, t10_report)

        assert audit["hypothesis_verdict"] == "SUPPORTED"
        assert "**成立（SUPPORTED）**" in markdown
        assert "持平" in " ".join(audit["hypothesis_reasons"])
        assert audit["calibration_evidence"]["id"]["auroc"]["beats_upstream_rlcr"] is False
        assert audit["calibration_evidence"]["id"]["auroc"]["worse_than_upstream_rlcr"] is False

    def test_t11_report_rejects_upstream_or_method_prompt_and_confidence_mismatch(self):
        for model_name, field, value, match in [
            ("RLCR-math", "prompt_name", "gen", "RLCR-math.*prompt_name"),
            ("RLCR-math", "confidence_source", "rubric", "RLCR-math.*confidence_source"),
            ("RLVR-math", "confidence_source", "response", "RLVR-math.*confidence_source"),
            ("rubric-rlcr", "prompt_name", "tabc", "rubric-rlcr.*prompt_name"),
        ]:
            with self.subTest(model_name=model_name, field=field, value=value, match=match):
                tmp_path = self._tmp_path()
                fixtures = CrossStackFixtures()
                paths = {
                    name: fixtures.write_summary(
                        tmp_path,
                        name,
                        run_name=(
                            "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                        ),
                    )
                    for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
                }
                payload = json.loads(paths[model_name].read_text(encoding="utf-8"))
                payload["metadata"]["models"][0][field] = value
                paths[model_name].write_text(json.dumps(payload), encoding="utf-8")
                results = {
                    name: EvaluationSummary.load(path, name) for name, path in paths.items()
                }
                t10_report = fixtures.write_t10_report(tmp_path)

                report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
                with pytest.raises(ValueError, match=match):
                    report.render(results, t10_report)

    def test_t11_report_rejects_upstream_summary_with_local_training_run(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234"
                    if name in ("RLCR-math", "rubric-rlcr")
                    else None
                ),
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        t10_report = fixtures.write_t10_report(tmp_path)

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        with pytest.raises(ValueError, match="RLCR-math.*upstream checkpoint"):
            report.render(results, t10_report)

    def test_t11_report_rejects_non_integer_max_model_len(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        payload = json.loads(paths["rubric-rlcr"].read_text(encoding="utf-8"))
        payload["metadata"]["generation"]["max_model_len"] = "not-an-int"
        paths["rubric-rlcr"].write_text(json.dumps(payload), encoding="utf-8")
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        t10_report = fixtures.write_t10_report(tmp_path)

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        with pytest.raises(ValueError, match="rubric-rlcr.*max_model_len"):
            report.render(results, t10_report)

    def test_t10_evidence_rejects_overall_status_inconsistent_with_criteria(self):
        tmp_path = self._tmp_path()
        broken = tmp_path / "report.json"
        broken.write_text(
            json.dumps(
                {
                    "run_name": "rubric-rlcr-full-abc1234",
                    "experiment_mode": "full",
                    "overall_status": "PASS",
                    "criteria": [
                        {"criterion_id": "training", "status": "PASS"},
                        {"criterion_id": "auroc", "status": "FAIL"},
                        {"criterion_id": "parse", "status": "PASS"},
                    ],
                    "evaluation": {"complete": True},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="overall_status.*disagrees"):
            T10AcceptanceEvidence.load(broken)

    def test_t10_evidence_rejects_incomplete_evaluation_marked_pass(self):
        tmp_path = self._tmp_path()
        broken = tmp_path / "report.json"
        broken.write_text(
            json.dumps(
                {
                    "run_name": "rubric-rlcr-full-abc1234",
                    "experiment_mode": "full",
                    "overall_status": "PASS",
                    "criteria": [
                        {"criterion_id": "training", "status": "PASS"},
                        {"criterion_id": "auroc", "status": "PASS"},
                        {"criterion_id": "parse", "status": "PASS"},
                    ],
                    "evaluation": {"complete": False},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="overall_status.*disagrees"):
            T10AcceptanceEvidence.load(broken)

    def test_t11_report_rejects_summary_missing_max_model_len(self):
        for model_name in ["RLCR-math", "RLVR-math", "rubric-rlcr"]:
            with self.subTest(model_name=model_name):
                tmp_path = self._tmp_path()
                fixtures = CrossStackFixtures()
                paths = {
                    name: fixtures.write_summary(
                        tmp_path,
                        name,
                        run_name=(
                            "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                        ),
                    )
                    for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
                }
                payload = json.loads(paths[model_name].read_text(encoding="utf-8"))
                del payload["metadata"]["generation"]["max_model_len"]
                paths[model_name].write_text(json.dumps(payload), encoding="utf-8")
                results = {
                    name: EvaluationSummary.load(path, name) for name, path in paths.items()
                }
                t10_report = fixtures.write_t10_report(tmp_path)

                report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
                with pytest.raises(ValueError, match=f"{model_name}.*max_model_len.*missing"):
                    report.render(results, t10_report)

    def test_t11_report_rejects_max_model_len_below_12288(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        payload = json.loads(paths["rubric-rlcr"].read_text(encoding="utf-8"))
        payload["metadata"]["generation"]["max_model_len"] = 12287
        paths["rubric-rlcr"].write_text(json.dumps(payload), encoding="utf-8")
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        t10_report = fixtures.write_t10_report(tmp_path)

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        with pytest.raises(ValueError, match="rubric-rlcr.*max_model_len.*12287.*below 12288"):
            report.render(results, t10_report)

    def test_t11_report_rejects_summary_missing_judge_metadata(self):
        for model_name in ["RLCR-math", "RLVR-math", "rubric-rlcr"]:
            with self.subTest(model_name=model_name):
                tmp_path = self._tmp_path()
                fixtures = CrossStackFixtures()
                paths = {
                    name: fixtures.write_summary(
                        tmp_path,
                        name,
                        run_name=(
                            "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                        ),
                    )
                    for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
                }
                payload = json.loads(paths[model_name].read_text(encoding="utf-8"))
                del payload["metadata"]["judge"]
                paths[model_name].write_text(json.dumps(payload), encoding="utf-8")
                results = {
                    name: EvaluationSummary.load(path, name) for name, path in paths.items()
                }
                t10_report = fixtures.write_t10_report(tmp_path)

                report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
                with pytest.raises(ValueError, match=f"{model_name}.*judge.*missing"):
                    report.render(results, t10_report)

    def test_t11_report_rejects_a_judge_that_is_not_llama_31_8b_instruct(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        payload = json.loads(paths["RLVR-math"].read_text(encoding="utf-8"))
        payload["metadata"]["judge"]["model_id"] = "/input0/Qwen2.5-7B"
        paths["RLVR-math"].write_text(json.dumps(payload), encoding="utf-8")
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        t10_report = fixtures.write_t10_report(tmp_path)

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        with pytest.raises(ValueError, match="RLVR-math.*judge.*Llama-3.1-8B-Instruct"):
            report.render(results, t10_report)

    def test_t11_report_rejects_a_nonzero_judge_temperature(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        payload = json.loads(paths["RLCR-math"].read_text(encoding="utf-8"))
        payload["metadata"]["judge"]["temperature"] = 0.7
        paths["RLCR-math"].write_text(json.dumps(payload), encoding="utf-8")
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        t10_report = fixtures.write_t10_report(tmp_path)

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        with pytest.raises(ValueError, match="RLCR-math.*judge.*temperature"):
            report.render(results, t10_report)

    def test_legacy_summary_missing_max_model_len_requires_explicit_verified_evidence(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths, _ = scenario.write_three_without_protocol_field(
            tmp_path, fixtures, "max_model_len"
        )
        t10_report = fixtures.write_t10_report(tmp_path)
        evidence_paths = []
        for index, path in enumerate(paths.values()):
            evidence_paths.append(
                ProtocolEvidenceFixture(tmp_path).write(
                    path, name=f"evidence-{index}.json"
                )
            )
        evidence = tuple(
            ProtocolEvidence.load(path) for path in evidence_paths
        )
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        report = CrossStackComparisonReport(
            PaperReference.load(REFERENCE_PATH), evidence
        )

        audit = report.as_dict(results, t10_report)
        markdown = report.render(results, t10_report)

        assert audit["hypothesis_verdict"] == "SUPPORTED"
        assert len(audit["protocol_evidence"]) == 3
        assert all(
            item["max_model_len"] == 12288
            for item in audit["protocol_evidence"]
        )
        assert "protocol evidence" in markdown or "协议证据" in markdown

    def test_protocol_evidence_rejects_a_tampered_summary(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths, _ = scenario.write_three_without_protocol_field(
            tmp_path, fixtures, "max_model_len"
        )
        evidence_path = ProtocolEvidenceFixture(tmp_path).write(paths["RLCR-math"])
        payload = json.loads(paths["RLCR-math"].read_text(encoding="utf-8"))
        payload["metadata"]["concurrency"] = 999
        paths["RLCR-math"].write_text(json.dumps(payload), encoding="utf-8")
        t10_report = fixtures.write_t10_report(tmp_path)
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        report = CrossStackComparisonReport(
            PaperReference.load(REFERENCE_PATH),
            (ProtocolEvidence.load(evidence_path),),
        )

        with pytest.raises(ValueError, match="protocol evidence.*summary_sha256|summary_sha256.*mismatch"):
            report.render(results, t10_report)

    def test_protocol_evidence_rejects_a_tampered_source_file(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths, _ = scenario.write_three_without_protocol_field(
            tmp_path, fixtures, "max_model_len"
        )
        fixture = ProtocolEvidenceFixture(tmp_path)
        evidence_path = fixture.write(paths["RLCR-math"])
        source = Path(json.loads(evidence_path.read_text())["source"])
        source.write_text("MAX_MODEL_LEN=6144\n", encoding="utf-8")

        with pytest.raises(ValueError, match="protocol evidence.*source_sha256|source_sha256.*mismatch"):
            ProtocolEvidence.load(evidence_path)

    def test_protocol_evidence_rejects_source_not_recording_the_declared_length(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths, _ = scenario.write_three_without_protocol_field(
            tmp_path, fixtures, "max_model_len"
        )
        evidence_path = ProtocolEvidenceFixture(tmp_path).write(
            paths["RLCR-math"], source_text="MAX_MODEL_LEN=6144\n"
        )

        with pytest.raises(ValueError, match="source.*12288|max_model_len"):
            ProtocolEvidence.load(evidence_path)

    def test_cli_t11_requires_protocol_evidence_for_legacy_summary(self):
        tmp_path = self._tmp_path()
        _stdout, _stderr = StringIO(), StringIO()
        with redirect_stdout(_stdout), redirect_stderr(_stderr):
            fixtures = CrossStackFixtures()
            paths, _ = scenario.write_three_without_protocol_field(
                tmp_path, fixtures, "max_model_len"
            )
            t10 = fixtures.write_t10_report(tmp_path)

            exit_code = PaperComparisonCommand().run(
                [
                    "--reference", str(REFERENCE_PATH),
                    "--result", f"RLCR-math={paths['RLCR-math']}",
                    "--result", f"RLVR-math={paths['RLVR-math']}",
                    "--result", f"rubric-rlcr={paths['rubric-rlcr']}",
                    "--t10-report", str(t10.source_path),
                    "--require-final",
                ]
            )

            assert exit_code == 2
            assert "max_model_len" in _stderr.getvalue()
            assert "Traceback" not in _stderr.getvalue()

    def test_cli_t11_accepts_verified_protocol_evidence_for_legacy_summaries(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths, _ = scenario.write_three_without_protocol_field(
            tmp_path, fixtures, "max_model_len"
        )
        t10 = fixtures.write_t10_report(tmp_path)
        evidence_paths = [
            ProtocolEvidenceFixture(tmp_path).write(
                path, name=f"evidence-{index}.json"
            )
            for index, path in enumerate(paths.values())
        ]
        output = tmp_path / "t11.md"
        json_output = tmp_path / "t11.json"
        arguments = [
            "--reference", str(REFERENCE_PATH),
            "--result", f"RLCR-math={paths['RLCR-math']}",
            "--result", f"RLVR-math={paths['RLVR-math']}",
            "--result", f"rubric-rlcr={paths['rubric-rlcr']}",
            "--t10-report", str(t10.source_path),
            "--require-final",
            "--output", str(output),
            "--json-output", str(json_output),
        ]
        for evidence_path in evidence_paths:
            arguments.extend(["--protocol-evidence", str(evidence_path)])

        exit_code = PaperComparisonCommand().run(arguments)

        assert exit_code == 0
        audit = json.loads(json_output.read_text(encoding="utf-8"))
        assert audit["hypothesis_verdict"] == "SUPPORTED"
        assert len(audit["protocol_evidence"]) == 3

    def test_t11_difference_diagnosis_derives_conclusions_from_audit_artifacts(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
                accuracy=0.4 if name == "RLCR-math" else 0.6,
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        t10_report = fixtures.write_t10_report(tmp_path)
        diagnostics_dir = Math500DiagnosticsFixture().write(
            tmp_path / "diagnostics",
            stored_accuracy=0.6,
            recomputed_accuracy=0.6,
            label_differences=0,
            cygnus_ge_20=5,
        )

        report = CrossStackComparisonReport(
            PaperReference.load(REFERENCE_PATH),
            math500_diagnostics=diagnostics_dir,
        )
        audit = report.as_dict(results, t10_report)
        markdown = report.render(results, t10_report)
        diagnosis = audit["difference_diagnosis"]

        assert diagnosis["status"] == "audit_artifacts_reviewed"
        assert any(
            item["model"] == "RLCR-math"
            and item["partition"] == "id"
            and item["metric"] == "accuracy"
            and item["delta_pp"] == pytest.approx(-32.7)
            for item in diagnosis["pipeline_violations"]
        )
        rejudge = {item["model"]: item for item in diagnosis["rejudge"]}
        assert rejudge["RLCR"]["stored_accuracy"] == 0.6
        assert rejudge["RLCR"]["label_differences"] == 0
        degeneracy = {
            item["model"]: item for item in diagnosis["degeneracy"]
        }
        assert degeneracy["cygnus-RLCR"]["consecutive_word_run_ge_20"] == 5
        assert degeneracy["cygnus-RLCR"]["gap_share"] == pytest.approx(0.05)
        assert degeneracy["cygnus-RLCR"]["share_classification"] == "minority"
        conclusions = {item["id"]: item["finding"] for item in diagnosis["conclusions"]}
        assert "判分" in conclusions["math_verifier"]
        assert "重复" in conclusions["repetition_degeneracy"]
        assert "生成路径" in conclusions["generation_path_boundary"]
        assert "唯一归因" in conclusions["generation_path_boundary"]
        assert "完整复现" in conclusions["generation_path_boundary"]
        assert any(
            source["path"].endswith("math500-RLCR-cygnus-rejudge.json")
            and len(source["sha256"]) == 64
            for source in diagnosis["sources"]
        )
        assert "## 差异排查结论" in markdown
        assert "RLCR-math" in markdown
        assert "生成路径" in markdown
        assert "唯一归因" in markdown

    def test_difference_diagnosis_changes_when_real_audit_numbers_change(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
                accuracy=0.4 if name == "RLCR-math" else 0.6,
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        t10_report = fixtures.write_t10_report(tmp_path)
        diagnostics_dir = Math500DiagnosticsFixture().write(
            tmp_path / "diagnostics",
            stored_accuracy=0.5,
            recomputed_accuracy=0.45,
            label_differences=7,
            cygnus_ge_20=40,
        )
        report = CrossStackComparisonReport(
            PaperReference.load(REFERENCE_PATH),
            math500_diagnostics=diagnostics_dir,
        )
        diagnosis = report.as_dict(results, t10_report)["difference_diagnosis"]
        degeneracy = {
            item["model"]: item for item in diagnosis["degeneracy"]
        }
        conclusions = {item["id"]: item["finding"] for item in diagnosis["conclusions"]}

        assert degeneracy["cygnus-RLCR"]["gap_share"] == pytest.approx(0.8)
        assert degeneracy["cygnus-RLCR"]["share_classification"] == "substantial"
        assert "14" in conclusions["math_verifier"]
        assert "标签差异" in conclusions["math_verifier"]
        assert "重复" in conclusions["repetition_degeneracy"]

    def test_t11_without_audit_artifacts_still_states_diagnosis_boundary(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        results = fixtures.write_three_summaries(tmp_path)
        t10_report = fixtures.write_t10_report(tmp_path)

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        audit = report.as_dict(results, t10_report)
        markdown = report.render(results, t10_report)
        diagnosis = audit["difference_diagnosis"]

        assert diagnosis["status"] == "rule_based_only"
        assert "未提供" in " ".join(diagnosis["limitations"])
        conclusions = {item["id"]: item["finding"] for item in diagnosis["conclusions"]}
        assert "生成路径" in conclusions["generation_path_boundary"]
        assert "唯一归因" in conclusions["generation_path_boundary"]
        assert "## 差异排查结论" in markdown

    def test_cli_accepts_math500_diagnostics_and_preserves_refuted_verdict(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
                accuracy=0.4 if name == "RLCR-math" else 0.6,
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        t10 = fixtures.write_t10_report(
            tmp_path,
            statuses={"training": "PASS", "auroc": "FAIL", "parse": "PASS"},
        )
        diagnostics_dir = Math500DiagnosticsFixture().write(
            tmp_path / "diagnostics"
        )
        json_output = tmp_path / "t11.json"
        output = tmp_path / "t11.md"

        exit_code = PaperComparisonCommand().run(
            [
                "--reference", str(REFERENCE_PATH),
                "--result", f"RLCR-math={paths['RLCR-math']}",
                "--result", f"RLVR-math={paths['RLVR-math']}",
                "--result", f"rubric-rlcr={paths['rubric-rlcr']}",
                "--t10-report", str(t10.source_path),
                "--math500-diagnostics", str(diagnostics_dir),
                "--require-final",
                "--output", str(output),
                "--json-output", str(json_output),
            ]
        )

        assert exit_code == 0
        audit = json.loads(json_output.read_text(encoding="utf-8"))
        assert audit["hypothesis_verdict"] == "REFUTED"
        assert audit["difference_diagnosis"]["status"] == "audit_artifacts_reviewed"
        assert "## 差异排查结论" in output.read_text(encoding="utf-8")

    def test_hypothesis_is_refuted_when_only_accuracy_drops_below_upstream_rlcr(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
                accuracy=0.5 if name == "rubric-rlcr" else 0.6,
                auroc=0.7,
                brier_score=0.2,
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }
        t10_report = fixtures.write_t10_report(tmp_path)

        report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        audit = report.as_dict(results, t10_report)

        assert audit["hypothesis_verdict"] == "REFUTED"
        assert "accuracy" in " ".join(audit["hypothesis_reasons"])
        assert audit["calibration_evidence"]["id"]["accuracy"]["delta"] == pytest.approx(-0.1)
        assert audit["calibration_evidence"]["id"]["accuracy"]["worse_than_upstream_rlcr"] is True
        assert audit["calibration_evidence"]["id"]["accuracy"]["beats_upstream_rlcr"] is False

    def test_hypothesis_accuracy_tie_is_supported_and_higher_accuracy_is_strictly_better(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        tie_paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
                accuracy=0.6,
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        tie_results = {
            name: EvaluationSummary.load(path, name)
            for name, path in tie_paths.items()
        }
        t10_report = fixtures.write_t10_report(tmp_path)
        tie_report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        tie_audit = tie_report.as_dict(tie_results, t10_report)
        assert tie_audit["hypothesis_verdict"] == "SUPPORTED"
        assert tie_audit["calibration_evidence"]["id"]["accuracy"]["beats_upstream_rlcr"] is False
        assert tie_audit["calibration_evidence"]["id"]["accuracy"]["worse_than_upstream_rlcr"] is False

        better_dir = tmp_path / "better"
        better_paths = {
            name: fixtures.write_summary(
                better_dir,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
                accuracy=0.7 if name == "rubric-rlcr" else 0.6,
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        better_results = {
            name: EvaluationSummary.load(path, name)
            for name, path in better_paths.items()
        }
        better_report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
        better_audit = better_report.as_dict(better_results, t10_report)
        assert better_audit["hypothesis_verdict"] == "SUPPORTED"
        assert better_audit["calibration_evidence"]["id"]["accuracy"]["beats_upstream_rlcr"] is True
        assert "ID accuracy" in " ".join(better_audit["hypothesis_reasons"])

    def test_hypothesis_accuracy_none_is_insufficient_data_but_t10_fail_stays_refuted(self):
        tmp_path = self._tmp_path()
        fixtures = CrossStackFixtures()
        paths = {
            name: fixtures.write_summary(
                tmp_path,
                name,
                run_name=(
                    "rubric-rlcr-full-abc1234" if name == "rubric-rlcr" else None
                ),
            )
            for name in ("RLCR-math", "RLVR-math", "rubric-rlcr")
        }
        payload = json.loads(paths["rubric-rlcr"].read_text(encoding="utf-8"))
        payload["summary"]["models"][0]["id_average"]["accuracy"] = None
        for row in payload["results"]:
            if row["dataset"] in ("MATH-500", "Big-Math-Digits", "GSM8K"):
                row["accuracy"] = None
        paths["rubric-rlcr"].write_text(json.dumps(payload), encoding="utf-8")
        results = {
            name: EvaluationSummary.load(path, name) for name, path in paths.items()
        }

        insufficient_report = CrossStackComparisonReport(
            PaperReference.load(REFERENCE_PATH)
        )
        insufficient = insufficient_report.as_dict(
            results, fixtures.write_t10_report(tmp_path)
        )
        assert insufficient["hypothesis_verdict"] == "INSUFFICIENT_DATA"
        assert "accuracy" in " ".join(insufficient["hypothesis_reasons"])

        fail_dir = tmp_path / "fail"
        fail_dir.mkdir()
        fail_fixtures = CrossStackFixtures()
        fail_t10 = fail_fixtures.write_t10_report(
            fail_dir,
            statuses={"training": "PASS", "auroc": "FAIL", "parse": "PASS"},
        )
        failed = insufficient_report.as_dict(results, fail_t10)
        assert failed["hypothesis_verdict"] == "REFUTED"
        assert "auroc" in " ".join(failed["hypothesis_reasons"])

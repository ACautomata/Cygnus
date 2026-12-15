import json
from pathlib import Path

import pytest

from cygnus.adapters.comparison_report import (
    CrossStackComparisonReport,
    T10AcceptanceEvidence,
)
from cygnus.adapters.paper_comparison import EvaluationSummary, PaperReference
from scripts.compare_paper_eval import PaperComparisonCommand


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
            "generation": {"temperature": 0.0, "max_tokens": 4096, "seed": 42},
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


def test_t11_report_marks_cross_stack_scope_and_records_model_provenance(
    tmp_path,
):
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


def test_t11_report_rejects_rubric_summary_bound_to_another_training_run(
    tmp_path,
):
    fixtures = CrossStackFixtures()
    results = fixtures.write_three_summaries(tmp_path)
    t10_report = fixtures.write_t10_report(
        tmp_path, run_name="rubric-rlcr-full-different"
    )

    report = CrossStackComparisonReport(PaperReference.load(REFERENCE_PATH))
    with pytest.raises(ValueError, match="training_run_name.*does not match"):
        report.render(results, t10_report)


def test_t11_report_rejects_rubric_summary_without_rubric_confidence_source(
    tmp_path,
):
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


def test_t11_report_shows_pipeline_validation_deltas_and_three_criteria(
    tmp_path,
):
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


def test_hypothesis_is_supported_when_t10_passes_and_rubric_beats_upstream_rlcr(
    tmp_path,
):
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


def test_hypothesis_is_refuted_when_a_t10_criterion_fails(tmp_path):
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


def test_hypothesis_is_refuted_when_rubric_calibration_is_no_better_than_rlcr(
    tmp_path,
):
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


def test_hypothesis_is_insufficient_data_when_calibration_metrics_are_undefined(
    tmp_path,
):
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


def test_cli_generates_t11_markdown_and_json_when_t10_report_is_provided(
    tmp_path,
):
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


def test_cli_require_final_fails_cleanly_without_t10_report(tmp_path, capsys):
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

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert "--t10-report" in captured.err
    assert "Traceback" not in captured.err


def test_t10_evidence_rejects_report_missing_required_criteria(tmp_path):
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


def test_cli_t11_rejects_torn_t10_report_without_traceback(tmp_path, capsys):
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

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "torn-report.json" in captured.err
    assert "Traceback" not in captured.err


def test_hypothesis_is_supported_not_refuted_when_calibration_ties_upstream_rlcr(
    tmp_path,
):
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


@pytest.mark.parametrize(
    ("model_name", "field", "value", "match"),
    [
        ("RLCR-math", "prompt_name", "gen", "RLCR-math.*prompt_name"),
        ("RLCR-math", "confidence_source", "rubric", "RLCR-math.*confidence_source"),
        ("RLVR-math", "confidence_source", "response", "RLVR-math.*confidence_source"),
        ("rubric-rlcr", "prompt_name", "tabc", "rubric-rlcr.*prompt_name"),
    ],
)
def test_t11_report_rejects_upstream_or_method_prompt_and_confidence_mismatch(
    tmp_path, model_name, field, value, match
):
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


def test_t11_report_rejects_upstream_summary_with_local_training_run(tmp_path):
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


def test_t11_report_rejects_non_integer_max_model_len(tmp_path):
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


def test_t10_evidence_rejects_overall_status_inconsistent_with_criteria(tmp_path):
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


def test_t10_evidence_rejects_incomplete_evaluation_marked_pass(tmp_path):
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

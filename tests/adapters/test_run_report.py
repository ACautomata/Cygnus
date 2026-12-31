import hashlib
import json
import subprocess
import sys
from pathlib import Path

from cygnus.adapters.health_attempts import HealthAttemptSelectionService
from cygnus.evaluation.acceptance import MathRunAcceptance
from cygnus.adapters.run_report import (
    AcceptanceEvaluator,
    EvaluationEvaluator,
    RunReportBuilder,
)
from cygnus.health.attempts import HealthAttemptSelection
from cygnus.cli.report_rubric_rlcr_run import RunReportCommand
import unittest
import tempfile

import pytest


ROOT = Path(__file__).resolve().parents[2]


class RunFixture:
    """Writes run artifacts through the same file formats as the launchers."""

    def __init__(self, run_dir: Path, mode: str = "full", steps: int = 234):
        self.run_dir = run_dir
        self.mode = mode
        self.steps = steps
        run_dir.mkdir(parents=True, exist_ok=True)

    def write_launch_env(self) -> None:
        values = {
            "EXPERIMENT_MODE": self.mode,
            "RUN_NAME": f"rubric-rlcr-{self.mode}-abcdef1",
            "RUN_SHA": "abcdef1",
            "MODEL_PATH": "/mnt/model/Qwen2.5-7B",
            "DATA_DIR": "/mnt/data/big-math-digits",
            "CKPT_ROOT": "/mnt/checkpoints",
            "RUN_DIR": str(self.run_dir),
            "CKPT_DIR": f"/mnt/checkpoints/cygnus/rubric-rlcr-{self.mode}-abcdef1/checkpoints",
            "TOTAL_STEPS": str(self.steps),
            "SAVE_FREQ": "10",
            "TRAIN_BATCH": "64" if self.mode == "full" else "2",
            "ROLLOUT_N": "32",
            "MINI_BATCH": "64" if self.mode == "full" else "2",
            "MAX_PROMPT_LEN": "1024",
            "MAX_RESPONSE_LEN": "4096" if self.mode == "full" else "768",
            "MICRO_BATCH": "1",
            "GPU_MEM_UTIL": "0.30",
            "TENSOR_PARALLEL": "1",
            "HEALTH_ENABLED": "1",
            "HEALTH_INTERVAL": "10",
            "HEALTH_SLICE_SIZE": "500",
            "HEALTH_SCORING_MAX_TOKENS": "512",
            "HEALTH_SLICE_PATH": "/mnt/data/health-slice-500.jsonl",
        }
        text = "".join(f"{key}={value}\n" for key, value in values.items())
        (self.run_dir / "launch_env.txt").write_text(text, encoding="utf-8")

    def write_training(self, exit_code: int = 0) -> None:
        records = [
            {
                "step": step,
                "data": {
                    "training/global_step": step,
                    "critic/rewards/mean": 0.2 + step / 1000,
                    "critic/score/mean": 0.5,
                    "actor/loss": 0.01,
                    "actor/grad_norm": 1.0,
                },
            }
            for step in range(1, self.steps + 1)
        ]
        self._write_jsonl(self.run_dir / "metrics.jsonl", records)
        (self.run_dir / "exit_code").write_text(
            f"{exit_code}\n", encoding="utf-8"
        )

    def write_health(
        self,
        auroc: float = 0.7,
        parse_failure_after: float = 0.005,
    ) -> None:
        steps = list(range(0, self.steps, 10))
        records = []
        for index, step in enumerate(steps):
            fraction = index / max(1, len(steps) - 1)
            records.append(
                {
                    "step": step,
                    "data": {
                        "health/n": 2000,
                        "health/groups": 500,
                        "health/error_count": 0,
                        "health/auroc": auroc,
                        "health/brier_score": 0.2,
                        "health/ece": 0.1,
                        "health/accuracy": 0.1 + 0.2 * fraction,
                        "health/reward_mean": 0.4 + 0.3 * fraction,
                        "health/correct_confidence_mean": 0.8,
                        "health/incorrect_confidence_mean": 0.4,
                        "health/correct_minus_incorrect_reward_gap_mean": 0.6,
                        "health/zero_reward_variance_group_fraction": 0.1,
                        "health/answer_length_tokens_mean": 300.0,
                        "health/format_mean": 0.9,
                        "health/outcome_mean": 0.1 + 0.2 * fraction,
                        "health/brier_term_mean": 0.8,
                        "health/parse_failure_rate_before": 0.02,
                        "health/parse_failure_rate_after": parse_failure_after,
                    },
                }
            )
        self._write_jsonl(self.run_dir / "health_metrics.jsonl", records)

    def write_reward_summary(self, parse_failure_after: float = 0.005) -> None:
        payload = {
            "n": self.steps * 2048,
            "accuracy": 0.3,
            "reward_mean": 0.7,
            "reask_parse_failure_rate_before": 0.02,
            "reask_parse_failure_rate_after": parse_failure_after,
        }
        (self.run_dir / "reward_summary.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    def write_evaluation(self) -> None:
        reference = json.loads(
            (ROOT / "configs" / "eval" / "paper-reference.json").read_text()
        )
        counts = {item["name"]: item["n"] for item in reference["datasets"]}
        payload = {
            "metadata": {
                "training_run_name": f"rubric-rlcr-{self.mode}-abcdef1",
                "checkpoint_dir": f"/mnt/checkpoints/cygnus/rubric-rlcr-{self.mode}-abcdef1/checkpoints/global_step_{self.steps}/actor/huggingface",
                "checkpoint_step": self.steps,
                "models": [
                    {"name": "rubric-rlcr", "confidence_source": "rubric"}
                ],
                "datasets": [{"name": name, "limit": None} for name in counts],
                "generation": {
                    "temperature": 0.0,
                    "max_tokens": 4096,
                    "max_model_len": 12288,
                    "rubric_max_tokens": 512,
                },
                "judge": {
                    "model_id": "/input0/Llama-3.1-8B-Instruct",
                    "temperature": 0.0,
                    "max_tokens": 20,
                    "seed": 42,
                },
            },
            "results": [
                {
                    "model": "rubric-rlcr",
                    "dataset": name,
                    "n": count,
                    "accuracy": 0.5,
                    "auroc": 0.7,
                    "brier_score": 0.2,
                    "ece": 0.1,
                    "parse_failures": 1,
                    "reask_count": 2,
                    "judge_parse_failures": 3,
                }
                for name, count in counts.items()
            ],
        }
        output = self.run_dir / "evaluation" / f"global_step_{self.steps}" / "summary.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload), encoding="utf-8")

    def _write_jsonl(self, path: Path, records: list[dict]) -> None:
        path.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )


class RunProtocolEvidenceFixture:
    """Builds legacy protocol evidence for the T10 evaluation summary."""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.summary = (
            run_dir / "evaluation" / "global_step_234" / "summary.json"
        )

    def remove_max_model_len(self) -> None:
        payload = json.loads(self.summary.read_text(encoding="utf-8"))
        del payload["metadata"]["generation"]["max_model_len"]
        self.summary.write_text(json.dumps(payload), encoding="utf-8")

    def write(self, max_model_len: int = 12288) -> Path:
        source = self.run_dir / "serve-launch.txt"
        source.write_text(f"MAX_MODEL_LEN={max_model_len}\n", encoding="utf-8")
        payload = {
            "schema_version": 1,
            "summary_sha256": hashlib.sha256(
                self.summary.read_bytes()
            ).hexdigest(),
            "max_model_len": max_model_len,
            "source": str(source),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
        path = self.run_dir / "protocol-evidence.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path


class CountingHealthSelection:
    """Record which steps the report builder asks the policy to select."""

    def __init__(self):
        self.selection = HealthAttemptSelection()
        self.selected_steps = []

    def identify(self, aggregate):
        return self.selection.identify(aggregate)

    def select(
        self,
        aggregates,
        rollout_counts=None,
        attempt_id=None,
        allow_aggregate_only=False,
        allow_audit_errors=False,
    ):
        self.selected_steps.append(int(aggregates[0]["step"]))
        return self.selection.select(
            aggregates,
            rollout_counts,
            attempt_id,
            allow_aggregate_only=allow_aggregate_only,
            allow_audit_errors=allow_audit_errors,
        )


class TestRunReport(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_complete_training_evidence_passes_all_three_criteria(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health(auroc=0.6, parse_failure_after=0.01)
        fixture.write_reward_summary(parse_failure_after=0.01)

        code = RunReportCommand().run([str(tmp_path)])

        assert code == 0
        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        statuses = {
            item["criterion_id"]: item["status"] for item in report["criteria"]
        }
        assert statuses == {
            "training": "PASS",
            "auroc": "PASS",
            "parse": "PASS",
        }
        assert report["overall_status"] == "INCOMPLETE"
        assert report["evaluation"]["complete"] is False
        evidence = {
            item["criterion_id"]: item["evidence"] for item in report["criteria"]
        }
        assert "234" in evidence["training"]
        assert "0.1000" in evidence["training"]
        assert "0.3000" in evidence["training"]
        assert "24" in evidence["auroc"]
        assert "0.6000" in evidence["auroc"]
        assert "1.00%" in evidence["parse"]

    def test_historical_acceptance_defaults_keep_512_and_reject_2048(self):
        assert AcceptanceEvaluator.EXPECTED_ENVIRONMENT["HEALTH_SCORING_MAX_TOKENS"] == "512"
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health(auroc=0.6, parse_failure_after=0.01)
        fixture.write_reward_summary(parse_failure_after=0.01)
        fixture.write_evaluation()

        launch_path = tmp_path / "launch_env.txt"
        launch_path.write_text(
            launch_path.read_text(encoding="utf-8").replace(
                "HEALTH_SCORING_MAX_TOKENS=512", "HEALTH_SCORING_MAX_TOKENS=2048"
            ),
            encoding="utf-8",
        )
        summary_path = (
            tmp_path / "evaluation" / "global_step_234" / "summary.json"
        )
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        payload["metadata"]["generation"]["rubric_max_tokens"] = 2048
        summary_path.write_text(json.dumps(payload), encoding="utf-8")

        RunReportCommand().run([str(tmp_path)])
        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["overall_status"] != "PASS"
        assert report["evaluation"]["complete"] is False
        assert any(
            "HEALTH_SCORING_MAX_TOKENS=2048，应为 512" in item["evidence"]
            for item in report["criteria"]
        )

    def test_report_entrypoints_accept_explicit_2048_protocol_budget(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health(auroc=0.6, parse_failure_after=0.01)
        fixture.write_reward_summary(parse_failure_after=0.01)
        fixture.write_evaluation()

        launch_path = tmp_path / "launch_env.txt"
        launch_path.write_text(
            launch_path.read_text(encoding="utf-8").replace(
                "HEALTH_SCORING_MAX_TOKENS=512", "HEALTH_SCORING_MAX_TOKENS=2048"
            ),
            encoding="utf-8",
        )
        summary_path = (
            tmp_path / "evaluation" / "global_step_234" / "summary.json"
        )
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        payload["metadata"]["generation"]["rubric_max_tokens"] = 2048
        summary_path.write_text(json.dumps(payload), encoding="utf-8")

        builder = RunReportBuilder(
            evaluator=MathRunAcceptance(health_scoring_max_tokens=2048),
            evaluation_evaluator=EvaluationEvaluator(rubric_max_tokens=2048),
        )
        report = builder.build(tmp_path)

        assert report.overall_status == "PASS"
        assert report.evaluation.complete is True
        assert {item.status.value for item in report.criteria} == {"PASS"}

        with pytest.raises(ValueError):
            MathRunAcceptance(health_scoring_max_tokens=0)
        with pytest.raises(ValueError):
            EvaluationEvaluator(rubric_max_tokens=-1)

    def test_threshold_breaches_fail_instead_of_being_hidden_by_training_progress(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health(auroc=0.599, parse_failure_after=0.0101)
        fixture.write_reward_summary(parse_failure_after=0.02)
        fixture.write_evaluation()

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        statuses = {
            item["criterion_id"]: item["status"] for item in report["criteria"]
        }
        assert statuses == {
            "training": "PASS",
            "auroc": "FAIL",
            "parse": "FAIL",
        }
        assert report["overall_status"] == "FAIL"

    def test_evaluation_without_explicit_no_limit_metadata_is_not_full(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "evaluation" / "global_step_234" / "summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        for dataset in payload["metadata"]["datasets"]:
            del dataset["limit"]
        path.write_text(json.dumps(payload), encoding="utf-8")

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["evaluation"]["complete"] is False
        assert report["overall_status"] == "INCOMPLETE"

    def test_evaluation_with_a_missing_metric_is_incomplete(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "evaluation" / "global_step_234" / "summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["results"][0]["auroc"] = None
        path.write_text(json.dumps(payload), encoding="utf-8")

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["overall_status"] == "INCOMPLETE"
        assert report["evaluation"]["complete"] is False
        assert "Acc/AUROC/Brier score/ECE" in " ".join(report["evaluation"]["errors"])

    def test_evaluation_from_another_checkpoint_is_not_accepted(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "evaluation" / "global_step_234" / "summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["metadata"]["training_run_name"] = "rubric-rlcr-smoke-other"
        path.write_text(json.dumps(payload), encoding="utf-8")

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["evaluation"]["complete"] is False
        assert report["overall_status"] == "INCOMPLETE"

    def test_full_eight_dataset_evaluation_completes_the_run_report(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()

        code = RunReportCommand().run([str(tmp_path)])

        assert code == 0
        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["overall_status"] == "PASS"
        assert report["evaluation"]["complete"] is True
        assert len(report["evaluation"]["results"]) == 8
        markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "| Dataset | n | Acc | AUROC | Brier score | ECE | Parse failures | Reasks | Judge parse failures |" in markdown
        for name in (
            "MATH-500",
            "Big-Math-Digits",
            "GSM8K",
            "GPQA",
            "CommonsenseQA",
            "HotPotQA",
            "SimpleQA",
            "TriviaQA",
        ):
            assert f"| {name} |" in markdown
        assert "## 打分器健康记录" in markdown
        assert "![打分器健康曲线](health_curves.svg)" in markdown
        assert "| 0 | 2000 |" in markdown
        assert "| 230 | 2000 |" in markdown
        svg = (tmp_path / "health_curves.svg").read_text(encoding="utf-8")
        assert svg.count("<polyline") == 6
        for label in (
            "AUROC",
            "Brier score",
            "ECE",
            "parse failure after re-ask",
            "accuracy",
            "reward",
        ):
            assert label in svg
        assert report["environment"]["CKPT_DIR"].endswith("/checkpoints")
        for artifact in (
            "launch_env.txt",
            "launch.sh",
            "recipe_overrides.txt",
            "metrics.jsonl",
            "health_metrics.jsonl",
            "reward_summary.json",
            "evaluation/global_step_234/summary.json",
        ):
            assert f"]({artifact})" in markdown
        assert report["environment"]["CKPT_DIR"] in markdown

    def test_a_torn_health_line_keeps_the_report_readable_and_incomplete(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        with (tmp_path / "health_metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write('{"step": 230, "data":')

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["overall_status"] == "INCOMPLETE"
        assert len(report["health"]["checks"]) == 24

    def test_smoke_artifacts_cannot_be_reported_as_a_complete_experiment(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path, mode="smoke", steps=12)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health(auroc=0.9, parse_failure_after=0.0)
        fixture.write_reward_summary(parse_failure_after=0.0)

        code = RunReportCommand().run([str(tmp_path)])

        assert code == 0
        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["overall_status"] == "INCOMPLETE"
        assert {item["status"] for item in report["criteria"]} == {"INCOMPLETE"}
        markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "不是完整 234 步" in markdown
        assert "不能作为完整训练结论" in markdown

    def test_evaluation_with_a_partial_dataset_count_is_incomplete(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "evaluation" / "global_step_234" / "summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["results"][0]["n"] = 100
        path.write_text(json.dumps(payload), encoding="utf-8")

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["evaluation"]["complete"] is False
        assert report["overall_status"] == "INCOMPLETE"
        assert "MATH-500" in " ".join(report["evaluation"]["errors"])

    def test_full_report_rejects_a_different_rollout_memory_contract(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "launch_env.txt"
        path.write_text(path.read_text().replace("GPU_MEM_UTIL=0.30", "GPU_MEM_UTIL=0.35"))

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text())
        assert report["overall_status"] == "INCOMPLETE"
        assert "GPU_MEM_UTIL" in " ".join(item["evidence"] for item in report["criteria"])

    def test_health_rollout_errors_make_acceptance_evidence_incomplete(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "health_metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["data"]["health/error_count"] = 2
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["overall_status"] == "INCOMPLETE"
        assert "health/error_count" in (tmp_path / "report.md").read_text()
        assert any(item["status"] == "INCOMPLETE" for item in report["criteria"])

    def test_evaluation_rejects_duplicate_rows_with_the_right_question_count(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "evaluation" / "global_step_234" / "summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["results"][-1] = payload["results"][0]
        path.write_text(json.dumps(payload), encoding="utf-8")

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["overall_status"] == "INCOMPLETE"
        assert report["evaluation"]["complete"] is False
        assert any("重复" in error for error in report["evaluation"]["errors"])

    def test_health_rollout_errors_make_acceptance_evidence_incomplete(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "health_metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["data"]["health/error_count"] = 2
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["overall_status"] == "INCOMPLETE"
        assert "health/error_count" in (tmp_path / "report.md").read_text(encoding="utf-8")
        assert any(item["status"] == "INCOMPLETE" for item in report["criteria"])

    def test_known_initial_auroc_failure_cannot_be_overwritten_by_later_health(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "health_metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["data"]["health/auroc"] = 0.549760
        rows[1]["data"]["health/auroc"] = 0.589352
        rows.append({"step": 0, "data": {"health/auroc": 0.99, "health/groups": 500}})
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text())
        auroc = next(item for item in report["criteria"] if item["criterion_id"] == "auroc")
        assert auroc["status"] == "FAIL"
        assert report["overall_status"] == "FAIL"

    def test_evaluation_missing_max_model_len_is_not_silently_completed(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        RunProtocolEvidenceFixture(tmp_path).remove_max_model_len()

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["evaluation"]["complete"] is False
        assert report["overall_status"] == "INCOMPLETE"
        assert "max_model_len" in " ".join(report["evaluation"]["errors"])

    def test_evaluation_missing_or_wrong_judge_is_not_completed(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "evaluation" / "global_step_234" / "summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["metadata"]["judge"] = {
            "model_id": "/input0/Qwen2.5-7B",
            "temperature": 0.0,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["evaluation"]["complete"] is False
        assert "judge" in " ".join(report["evaluation"]["errors"])
        assert "Llama-3.1-8B-Instruct" in " ".join(report["evaluation"]["errors"])

    def test_evaluation_nonzero_judge_temperature_is_not_completed(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "evaluation" / "global_step_234" / "summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["metadata"]["judge"]["temperature"] = 0.7
        path.write_text(json.dumps(payload), encoding="utf-8")

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["evaluation"]["complete"] is False
        assert "judge temperature" in " ".join(report["evaluation"]["errors"])

    def test_legacy_t10_summary_accepts_verified_protocol_evidence(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        protocol = RunProtocolEvidenceFixture(tmp_path)
        protocol.remove_max_model_len()
        evidence_path = protocol.write()

        exit_code = RunReportCommand().run(
            [str(tmp_path), "--protocol-evidence", str(evidence_path)]
        )

        assert exit_code == 0
        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert report["evaluation"]["complete"] is True
        assert report["overall_status"] == "PASS"

    def test_training_criterion_fails_on_mid_run_health_collapse_and_recovery(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "health_metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[12]["data"]["health/accuracy"] = 0.05
        rows[12]["data"]["health/reward_mean"] = 0.10
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        training = next(
            item for item in report["criteria"] if item["criterion_id"] == "training"
        )
        assert training["status"] == "FAIL"
        assert report["overall_status"] == "FAIL"
        assert "回撤" in training["evidence"]

    def test_training_criterion_fails_when_training_reward_collapses_and_recovers(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[120]["data"]["critic/rewards/mean"] = 0.01
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        training = next(
            item for item in report["criteria"] if item["criterion_id"] == "training"
        )
        assert training["status"] == "FAIL"
        assert report["overall_status"] == "FAIL"
        assert "回撤" in training["evidence"]

    def test_training_criterion_is_incomplete_when_a_training_metric_is_missing(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        del rows[120]["data"]["actor/loss"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        training = next(
            item for item in report["criteria"] if item["criterion_id"] == "training"
        )
        assert training["status"] == "INCOMPLETE"
        assert report["overall_status"] == "INCOMPLETE"
        assert "actor/loss" in training["evidence"]

    def test_training_criterion_is_incomplete_when_a_health_point_is_incomplete(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "health_metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        del rows[12]["data"]["health/format_mean"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        training = next(
            item for item in report["criteria"] if item["criterion_id"] == "training"
        )
        assert training["status"] == "INCOMPLETE"
        assert report["overall_status"] == "INCOMPLETE"
        assert "健康点" in training["evidence"]

    def test_training_criterion_is_incomplete_with_duplicate_training_steps(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows.append(dict(rows[120]))
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        training = next(
            item for item in report["criteria"] if item["criterion_id"] == "training"
        )
        assert training["status"] == "INCOMPLETE"
        assert "重复" in training["evidence"]

    def test_training_evidence_reports_all_health_points_and_drawdowns(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
        training = next(
            item for item in report["criteria"] if item["criterion_id"] == "training"
        )
        assert training["status"] == "PASS"
        assert "24/24" in training["evidence"]
        assert "回撤" in training["evidence"]
        assert "234/234" in training["evidence"]
        assert "24 个健康点的全部轨迹" in markdown
        assert "第 0 与第 230 步" not in markdown

    def test_training_criterion_is_incomplete_with_duplicate_health_steps(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "health_metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows.append(dict(rows[12]))
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        training = next(
            item for item in report["criteria"] if item["criterion_id"] == "training"
        )
        assert training["status"] == "INCOMPLETE"
        assert "健康点" in training["evidence"]
        assert any(
            item["kind"] == "selection_error"
            and "duplicate legacy aggregate health row" in item["detail"]
            for item in report["health"]["issues"]
        )
        assert report["overall_status"] == "INCOMPLETE"

    def test_training_criterion_rejects_a_fractional_health_group_count(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "health_metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[12]["data"]["health/groups"] = 500.5
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

        RunReportCommand().run([str(tmp_path)])

        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        training = next(
            item for item in report["criteria"] if item["criterion_id"] == "training"
        )
        assert training["status"] == "INCOMPLETE"
        assert "health/groups" in training["evidence"]

    def test_failed_retry_does_not_hide_a_complete_health_attempt(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "health_metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row["attempt_id"] = "complete"
        rows.append({
            "step": 10,
            "attempt_id": "failed",
            "data": {"health/n": 0, "health/error": "preempted"},
        })
        fixture._write_jsonl(path, rows)

        assert RunReportCommand().run([str(tmp_path)]) == 0
        report = json.loads((tmp_path / "report.json").read_text())
        assert report["overall_status"] == "PASS"

    def test_truncated_summary_keeps_an_incomplete_report(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        (tmp_path / "reward_summary.json").write_text('{"n":')
        (tmp_path / "evaluation" / "global_step_234" / "summary.json").write_text('{"metadata":')

        assert RunReportCommand().run([str(tmp_path)]) == 0
        report = json.loads((tmp_path / "report.json").read_text())
        assert report["overall_status"] == "INCOMPLETE"
        assert report["evaluation"]["complete"] is False

    def test_report_entry_point_does_not_import_math_verify(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        script = (
            "import sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "sys.modules['math_verify'] = None; "
        "from cygnus.cli import main; "
        f"raise SystemExit(main(['report', 'rubric-rlcr', {str(tmp_path)!r}]))"
        )
        result = subprocess.run(
            [sys.executable, "-S", "-I", "-c", script],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert json.loads((tmp_path / "report.json").read_text())["overall_status"] == "PASS"

    def test_report_table_and_curves_exclude_discarded_and_partial_attempts(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        rows = [
            json.loads(line)
            for line in (tmp_path / "health_metrics.jsonl").read_text().splitlines()
        ]
        discarded = [
            dict(
                row,
                attempt_id="discarded",
                data=dict(
                    row["data"],
                    **{
                        "health/n": 999,
                        "health/error": "interrupted before aggregate completion",
                    },
                ),
            )
            for row in rows
        ]
        partial = dict(
            rows[0],
            step=10,
            attempt_id="partial",
            data=dict(rows[0]["data"], **{"health/error": "interrupted"}),
        )
        rows = [dict(row, attempt_id="complete") for row in rows]
        fixture._write_jsonl(
            tmp_path / "health_metrics.jsonl", rows + discarded + [partial]
        )

        assert RunReportCommand().run([str(tmp_path)]) == 0
        report = json.loads((tmp_path / "report.json").read_text())
        assert report["overall_status"] == "PASS"
        assert all(row["data"]["health/n"] == 2000 for row in report["health"]["checks"])
        assert all(row["attempt_id"] == "complete" for row in report["health"]["checks"])
        assert "999" not in (tmp_path / "report.md").read_text()
        assert "999" not in (tmp_path / "health_curves.svg").read_text()

    def test_malformed_health_attempts_do_not_supply_acceptance_values(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        rows = [
            dict(
                json.loads(line),
                attempt_id="partial",
                data=dict(json.loads(line)["data"], **{"health/n": "invalid"}),
            )
            for line in (tmp_path / "health_metrics.jsonl").read_text().splitlines()
        ]
        fixture._write_jsonl(tmp_path / "health_metrics.jsonl", rows)

        assert RunReportCommand().run([str(tmp_path)]) == 0
        report = json.loads((tmp_path / "report.json").read_text())
        assert report["overall_status"] == "INCOMPLETE"
        assert report["health"]["checks"] == []
        assert {item["kind"] for item in report["health"]["issues"]} == {
            "selection_error"
        }
        assert all(item["status"] == "INCOMPLETE" for item in report["criteria"])

    def test_audit_gap_is_reported_without_discarding_a_complete_aggregate(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "health_metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[1] = dict(
            rows[1],
            data=dict(
                rows[1]["data"],
                **{
                    "health/audit_error": "one audit write still missing",
                    "health/audit_error_count": 1,
                },
            ),
        )
        fixture._write_jsonl(path, rows)

        assert RunReportCommand().run([str(tmp_path)]) == 0
        report = json.loads((tmp_path / "report.json").read_text())
        assert report["overall_status"] == "PASS"
        assert len(report["health"]["checks"]) == 24
        assert report["health"]["issues"] == [
            {
                "step": rows[1]["step"],
                "attempt_id": "legacy-unidentified",
                "kind": "audit_error",
                "detail": "one audit write still missing",
            }
        ]
        assert "健康记录问题" in (tmp_path / "report.md").read_text()

    def test_run_report_builder_selects_each_health_step_once(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "health_metrics.jsonl"
        rows = [
            dict(json.loads(line), attempt_id="complete")
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        rows.append({
            "step": 10,
            "attempt_id": "failed",
            "data": {"health/n": 0, "health/error": "preempted"},
        })
        fixture._write_jsonl(path, rows)
        counting = CountingHealthSelection()

        report = RunReportBuilder(
            selection=HealthAttemptSelectionService(selection=counting)
        ).build(tmp_path)

        assert len(report.health) == 24
        assert counting.selected_steps == list(range(0, 234, 10))
        assert report.health_issues == (
            {
                "step": 10,
                "attempt_id": "failed",
                "kind": "discarded_attempt",
                "detail": "preempted",
            },
        )

    def test_run_report_builder_selects_each_health_step_once(self):
        tmp_path = self._tmp_path
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()
        fixture.write_evaluation()
        path = tmp_path / "health_metrics.jsonl"
        rows = [
            dict(json.loads(line), attempt_id="complete")
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        rows.append({
            "step": 10,
            "attempt_id": "failed",
            "data": {"health/n": 0, "health/error": "preempted"},
        })
        fixture._write_jsonl(path, rows)
        counting = CountingHealthSelection()

        report = RunReportBuilder(
            selection=HealthAttemptSelectionService(selection=counting)
        ).build(tmp_path)

        assert len(report.health) == 24
        assert counting.selected_steps == list(range(0, 234, 10))
        assert report.health_issues == (
            {
                "step": 10,
                "attempt_id": "failed",
                "kind": "discarded_attempt",
                "detail": "preempted",
            },
        )

    def test_acceptance_evaluator_uses_pre_selected_health_rows_without_reselecting(self):
        evaluator = AcceptanceEvaluator()
        steps = list(range(0, 234, 10))
        health = [
            {
                "step": step,
                "attempt_id": "selected",
                "data": {
                    "health/n": 2000,
                    "health/groups": 500,
                    "health/error_count": 0,
                    "health/auroc": 0.7,
                    "health/brier_score": 0.2,
                    "health/ece": 0.1,
                    "health/accuracy": 0.1 + 0.2 * index / 23,
                    "health/reward_mean": 0.4 + 0.3 * index / 23,
                    "health/correct_confidence_mean": 0.8,
                    "health/incorrect_confidence_mean": 0.4,
                    "health/correct_minus_incorrect_reward_gap_mean": 0.6,
                    "health/zero_reward_variance_group_fraction": 0.1,
                    "health/answer_length_tokens_mean": 300.0,
                    "health/format_mean": 0.9,
                    "health/outcome_mean": 0.1 + 0.2 * index / 23,
                    "health/brier_term_mean": 0.8,
                    "health/parse_failure_rate_before": 0.02,
                    "health/parse_failure_rate_after": 0.005,
                },
            }
            for index, step in enumerate(steps)
        ]
        training = [
            {
                "step": step,
                "data": {
                    "training/global_step": step,
                    "critic/rewards/mean": 0.2 + step / 1000,
                    "critic/score/mean": 0.5,
                    "actor/loss": 0.01,
                    "actor/grad_norm": 1.0,
                },
            }
            for step in range(1, 235)
        ]

        criteria = evaluator.evaluate(
            environment=dict(AcceptanceEvaluator.EXPECTED_ENVIRONMENT),
            training_metrics=training,
            health_metrics=health,
            reward_summary={"reask_parse_failure_rate_after": 0.005},
            exit_code=0,
        )

        assert {item.criterion_id: item.status.value for item in criteria} == {
            "training": "PASS",
            "auroc": "PASS",
            "parse": "PASS",
        }

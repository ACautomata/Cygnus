"""The fixed-checkpoint old/new rubric comparison CLI seam.

Traced production paths: cygnus/cli/eval_rubric_prompt_comparison.py,
cygnus/adapters/prompt_comparison.py, and
cygnus/evaluation/prompt_comparison.py.
"""

import json
import threading
from pathlib import Path

from cygnus.adapters.datasets import DatasetSpec, EvalExample
from cygnus.adapters.generator import GenerationRequest, GenerationResponse
from cygnus.adapters.judge import JudgeCatalog
from cygnus.adapters.prompts import GEN_PROMPT
from cygnus.reward.model import RolloutRecord
from cygnus.reward.reflective import ReflectiveRubric
from cygnus.evaluation.prompt_comparison import (
    RubricPromptComparisonReporter,
    ScoringResponseQuality,
)
from cygnus.reward.rubric import Rubric
from cygnus.cli.eval_rubric_prompt_comparison import RubricPromptComparisonCommand
from cygnus.cli.report_rubric_prompt_comparison import RubricPromptComparisonReportCommand
from tests.adapters.fakes import StaticDatasetLoader
from tests.adapters.test_paired_eval import AnswerJudge, PairedEvaluationFixture
import unittest
import tempfile


class ConcurrentGenerator:
    def __init__(self):
        self.requests = []
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def generate(self, request):
        with self.lock:
            self.requests.append(request)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        threading.Event().wait(0.05)
        with self.lock:
            self.active -= 1
        if any("Reflective checks:" in m.content or "Rubric:" in m.content for m in request.messages):
            return GenerationResponse(
                text=PairedEvaluationFixture().scoring_response(0.8),
                finish_reason="stop",
            )
        return GenerationResponse(
            text="<think>calculation</think><answer>7</answer>",
            finish_reason="stop",
        )

class PromptComparisonGenerator:
    """Returns two scripted scoring responses after the one saved solve."""

    def __init__(self):
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        if len(self.requests) == 1:
            return GenerationResponse(
                text="<think>3 + 4 = 7</think><answer>7</answer>",
                finish_reason="stop",
            )
        confidence = 0.6 if len(self.requests) == 2 else 0.8
        return GenerationResponse(
            text=PairedEvaluationFixture().scoring_response(confidence),
            finish_reason="stop",
        )


class ServedCheckpoint:
    """Records the checkpoint identity check made by the public command."""

    def __init__(self):
        self.calls = []

    def verify_checkpoint(self, urls, served_model, checkpoint, timeout_seconds):
        self.calls.append((tuple(urls), served_model, checkpoint))


class ComparisonHarness:
    """Runs the public CLI against a stable one-example fixture."""

    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path
        self.config_path = tmp_path / "comparison.json"
        self.output = tmp_path / "comparison"
        self.checkpoint = tmp_path / "global_step_234"
        self.write_config()
        self.generator = PromptComparisonGenerator()
        self.examples = [
            EvalExample(
                example_id="MATH-500:0",
                question="What is 3 + 4?",
                gold_answer="SECRET-GOLD-7-WRONG",
            )
        ]

    def write_config(self):
        self.config_path.write_text(
            json.dumps(
                {
                    "output_dir": str(self.tmp_path / "runs"),
                    "generation": {"temperature": 0.0, "seed": 42},
                    "datasets": [{
                        "name": "MATH-500",
                        "dataset_id": "HuggingFaceH4/MATH-500",
                        "correctness": "math",
                        "domain": "id",
                    }],
                    "models": [{
                        "name": "rubric-rlcr-step234",
                        "model_id": str(self.checkpoint),
                        "prompt_name": "gen",
                        "confidence_source": "rubric",
                    }],
                }
            ), encoding="utf-8",
        )

    def command(self):
        return RubricPromptComparisonCommand(
            environment={},
            generator_factory=lambda urls, served, timeout: self.generator,
            judge_catalog_factory=lambda config, args, needs: JudgeCatalog(
                math_judge=AnswerJudge(), exact_judge=AnswerJudge()
            ),
            dataset_loader=StaticDatasetLoader({"MATH-500": self.examples}),
            model_catalog=ServedCheckpoint(),
            )

    def run(self):
        return self.command().run([
            "--config", str(self.config_path),
            "--model", "rubric-rlcr-step234",
            "--output", str(self.output),
        ])


class TestRubricPromptComparisonCli(unittest.TestCase):
    def _make_tmp_path(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name)

    def test_one_saved_solve_feeds_old_and_new_single_user_requests(self):
        tmp_path = self._make_tmp_path()
        config_path = tmp_path / "comparison.json"
        config_path.write_text(
            json.dumps(
                {
                    "output_dir": str(tmp_path / "runs"),
                    "generation": {"temperature": 0.0, "seed": 42},
                    "datasets": [
                        {
                            "name": "MATH-500",
                            "dataset_id": "HuggingFaceH4/MATH-500",
                            "local_path": str(tmp_path / "MATH-500"),
                            "correctness": "math",
                            "domain": "id",
                        }
                    ],
                    "models": [
                        {
                            "name": "rubric-rlcr-step234",
                            "model_id": str(tmp_path / "global_step_234"),
                            "prompt_name": "gen",
                            "confidence_source": "rubric",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        generator = PromptComparisonGenerator()
        served = ServedCheckpoint()
        command = RubricPromptComparisonCommand(
            environment={},
            generator_factory=lambda urls, served_model, timeout: generator,
            judge_catalog_factory=lambda config, args, needs: JudgeCatalog(
                math_judge=AnswerJudge(), exact_judge=AnswerJudge()
            ),
            dataset_loader=StaticDatasetLoader(
                {
                    "MATH-500": [
                        EvalExample(
                            example_id="MATH-500:0",
                            question="What is 3 + 4?",
                            gold_answer="SECRET-GOLD-7-WRONG",
                        )
                    ]
                }
            ),
            model_catalog=served,
        )

        code = command.run(
            [
                "--config",
                str(config_path),
                "--model",
                "rubric-rlcr-step234",
                "--output",
                str(tmp_path / "comparison"),
            ]
        )

        assert code == 0
        assert len(generator.requests) == 3
        solve_request, old_request, new_request = generator.requests
        assert all(request.temperature == 0.0 for request in generator.requests)
        assert all(request.seed == 42 for request in generator.requests)
        assert [message.role for message in old_request.messages] == ["system", "user"]
        assert [message.role for message in new_request.messages] == ["system", "user"]
        assert old_request.messages[0].content == GEN_PROMPT
        assert new_request.messages[0].content == ReflectiveRubric.SYSTEM_PROMPT
        assert "<think>" not in new_request.messages[0].content
        assert "<answer>" not in new_request.messages[0].content
        for request in (old_request, new_request):
            content = request.messages[1].content
            assert content.count("What is 3 + 4?") == 1
            assert content.count("<think>3 + 4 = 7</think><answer>7</answer>") == 1
            assert "SECRET-GOLD-7" not in content
        assert Rubric().text() in old_request.messages[1].content
        assert old_request.messages[1].content != new_request.messages[1].content
        assert served.calls == [
            (
                ("http://127.0.0.1:8000/v1",),
                str(tmp_path / "global_step_234"),
                str(tmp_path / "global_step_234"),
            )
        ]

        records = [
            json.loads(line)
            for line in (tmp_path / "comparison" / "prompt_responses.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert [record["prompt_version"] for record in records] == [
            "legacy-single-user-v1",
            "reflective-v2",
        ]
        assert len({record["prompt_hash"] for record in records}) == 2
        assert all(len(record["messages"]) == 2 for record in records)
        assert all(record["outcome"] == 0 for record in records)
        assert all(record["confidence"] is not None for record in records)
        assert all(record["finish_reason"] == "stop" for record in records)
        assert all(record["truncated"] is False for record in records)
        new_record = records[1]
        assert new_record["response"].count("<analysis>") == 1
        assert new_record["response"].count("</analysis>") == 1
        assert new_record["response"].endswith("</confidence>")
        assert new_record["parse_failure"] is None
        assert new_record["messages"] == [
            {"role": turn.role, "content": turn.content}
            for turn in ReflectiveRubric().request(
                RolloutRecord(
                    rollout_id="MATH-500:0",
                    group_id="MATH-500",
                    question="What is 3 + 4?",
                    solve_segment="<think>3 + 4 = 7</think><answer>7</answer>",
                    gold_answer="INDEPENDENT-GOLD-SENTINEL",
                ),
            ).turns
        ]

    def test_complete_resume_reuses_saved_records_without_regenerating(self):
        tmp_path = self._make_tmp_path()
        harness = ComparisonHarness(tmp_path)
        assert harness.run() == 0
        original_requests = list(harness.generator.requests)

        assert harness.run() == 0

        assert harness.generator.requests == original_requests
        assert len((harness.output / "solve_segments.jsonl").read_text().splitlines()) == 1
        assert len((harness.output / "prompt_responses.jsonl").read_text().splitlines()) == 2

    def test_resume_generates_only_the_missing_prompt_response(self):
        tmp_path = self._make_tmp_path()
        harness = ComparisonHarness(tmp_path)
        assert harness.run() == 0
        journal = harness.output / "prompt_responses.jsonl"
        saved = journal.read_text(encoding="utf-8").splitlines()
        journal.write_text(saved[0] + "\n", encoding="utf-8")

        assert harness.run() == 0

        assert len(harness.generator.requests) == 4
        resumed_request = harness.generator.requests[-1]
        assert "Reflective checks:" in resumed_request.messages[1].content
        assert len(journal.read_text().splitlines()) == 2

    def test_resume_refuses_a_different_checkpoint(self):
        tmp_path = self._make_tmp_path()
        harness = ComparisonHarness(tmp_path)
        assert harness.run() == 0
        harness.checkpoint = tmp_path / "another-checkpoint"
        harness.write_config()

        assert harness.run() == 2
        assert len(harness.generator.requests) == 3

    def test_resume_recomputes_the_full_request_and_refuses_tampering(self):
        tmp_path = self._make_tmp_path()
        harness = ComparisonHarness(tmp_path)
        assert harness.run() == 0
        journal = harness.output / "prompt_responses.jsonl"
        records = [json.loads(line) for line in journal.read_text().splitlines()]
        records[0]["messages"][1]["content"] += "\nUNREPORTED PROMPT CHANGE"
        journal.write_text(
            "\n".join(json.dumps(record) for record in records) + "\n",
            encoding="utf-8",
        )

        assert harness.run() == 2
        assert len(harness.generator.requests) == 3

    def test_invalid_and_truncated_responses_stay_out_of_calibration(self):
        tmp_path = self._make_tmp_path()
        harness = ComparisonHarness(tmp_path)
        responses = [
            GenerationResponse(
                text="<think>3 + 4 = 7</think><answer>7</answer>",
                finish_reason="stop",
            ),
            GenerationResponse(text="<confidence>0.6</confidence>", finish_reason="stop"),
            GenerationResponse(
                text="<analysis>1. incomplete</analysis><confidence>0.9</confidence>",
                finish_reason="length",
            ),
        ]
        harness.generator.responses = responses
        original_generate = harness.generator.generate

        def scripted(request):
            harness.generator.requests.append(request)
            return responses[len(harness.generator.requests) - 1]

        harness.generator.generate = scripted

        assert harness.run() == 0
        records = [
            json.loads(line)
            for line in (harness.output / "prompt_responses.jsonl")
            .read_text().splitlines()
        ]
        assert [record["confidence"] for record in records] == [None, None]
        assert [record["parse_failure"] for record in records] == [
            "missing_analysis", "truncated"
        ]
        assert records[0]["best_effort_confidence"] == 0.6
        summary = json.loads((harness.output / "summary.json").read_text())
        assert "report" in summary
        assert summary["metadata"]["evidence_status"] == "insufficient_evidence"

    def test_quality_report_separates_grounding_resolving_and_length(self):
        tmp_path = self._make_tmp_path()
        harness = ComparisonHarness(tmp_path)
        grounded = (
            "<analysis>\n"
            "1. The step 3 + 4 = 7 is the only arithmetic claim, so it supports the answer.\n"
            "2. I see no sign or unit change.\n"
            "3. Counting from 3 by 4 gives 7.\n"
            "4. The saved answer addresses the sum.\n"
            "</analysis>\n<confidence>0.6</confidence>"
        )
        re_solved = (
            "<analysis>\n1. Generic uncertainty.\n2. Generic arithmetic.\n"
            "3. Recomputed the problem: <answer>8</answer>.\n4. New answer.\n"
            "</analysis>\n<confidence>0.8</confidence>"
        )
        scripted = [
            GenerationResponse(
                text="<think>3 + 4 = 7</think><answer>7</answer>",
                finish_reason="stop",
            ),
            GenerationResponse(text=grounded, finish_reason="stop"),
            GenerationResponse(text=re_solved, finish_reason="stop"),
        ]

        def generate(request):
            harness.generator.requests.append(request)
            return scripted[len(harness.generator.requests) - 1]

        harness.generator.generate = generate
        assert harness.run() == 0

        report = json.loads((harness.output / "summary.json").read_text())["report"]
        legacy = report["versions"]["legacy-single-user-v1"]
        reflective = report["versions"]["reflective-v2"]
        assert legacy["concrete_evidence_rate"] == 1.0
        assert reflective["concrete_evidence_rate"] == 0.0
        assert legacy["re_solving_rate"] is None
        assert legacy["re_solving_undefined_n"] == 1
        assert reflective["re_solving_rate"] == 1.0
        assert reflective["re_solving_defined_n"] == 1
        assert reflective["length_characters"]["n"] == 1
        assert reflective["length_characters"]["max"] == len(re_solved)
        assert report["quality_proxy_version"] == "lexical-proxy-v1"

    def test_decision_uses_predeclared_format_and_calibration_thresholds(self):
        versions = {
            "legacy-single-user-v1": {
                "n": 100, "valid_calibration_n": 95,
                "parse_rate": 0.95, "brier_score": 0.20, "auroc": 0.80,
            },
            "reflective-v2": {
                "n": 100, "valid_calibration_n": 93,
                "parse_rate": 0.93, "brier_score": 0.22, "auroc": 0.77,
            },
        }
        retained = RubricPromptComparisonReporter.decision(versions)
        assert retained["status"] == "retain_reflective"
        assert retained["reasons"] == []

        versions["reflective-v2"] = {
            "n": 100, "valid_calibration_n": 70,
            "parse_rate": 0.70, "brier_score": 0.30, "auroc": 0.60,
        }
        review = RubricPromptComparisonReporter.decision(versions)
        assert review["status"] == "human_review"
        assert review["reasons"] == [
            "parse_rate_regression_over_0_10",
            "brier_regression_over_0_05",
            "auroc_regression_over_0_10",
        ]

    def test_configured_concurrency_overlaps_generation(self):
        tmp_path = self._make_tmp_path()
        harness = ComparisonHarness(tmp_path)
        harness.examples.append(
            EvalExample(
                example_id="MATH-500:1",
                question="What is 5 + 6?",
                gold_answer="11",
            )
        )
        config = json.loads(harness.config_path.read_text())
        config["concurrency"] = 2
        harness.config_path.write_text(json.dumps(config), encoding="utf-8")


        harness.generator = ConcurrentGenerator()

        assert harness.run() == 0
        assert harness.generator.max_active >= 2
        assert len(harness.generator.requests) == 6

    def test_new_answer_tag_counts_as_resolving_even_when_it_repeats_the_answer(self):
        quality = ScoringResponseQuality()
        assert quality.re_solving(
            "Checked <answer>7</answer>", "<answer>7</answer>"
        ) is True
        assert quality.re_solving("No new answer", "<answer>7</answer>") is None

    def test_report_cli_renders_provenance_metrics_and_review_boundary(self):
        tmp_path = self._make_tmp_path()
        harness = ComparisonHarness(tmp_path)
        assert harness.run() == 0
        output = tmp_path / "comparison.md"

        code = RubricPromptComparisonReportCommand().run([
            "--summary", str(harness.output / "summary.json"),
            "--output", str(output),
        ])

        assert code == 0
        markdown = output.read_text()
        assert "Fixed-checkpoint rubric prompt comparison" in markdown
        assert "legacy-single-user-v1" in markdown
        assert "reflective-v2" in markdown
        assert "valid n" in markdown
        assert "quality_proxy_version" not in markdown
        assert "lexical-proxy-v1" in markdown
        assert "does not" in markdown

    def test_resume_refuses_duplicate_prompt_records(self):
        tmp_path = self._make_tmp_path()
        harness = ComparisonHarness(tmp_path)
        assert harness.run() == 0
        journal = harness.output / "prompt_responses.jsonl"
        rows = journal.read_text().splitlines()
        journal.write_text("\n".join(rows + [rows[0]]) + "\n", encoding="utf-8")

        assert harness.run() == 2
        assert len(harness.generator.requests) == 3

    def test_single_outcome_or_missing_metric_cannot_auto_retain_prompt(self):
        versions = {
            "legacy-single-user-v1": {
                "n": 2, "parse_rate": 1.0, "valid_calibration_n": 2,
                "brier_score": 0.1, "auroc": None,
            },
            "reflective-v2": {
                "n": 2, "parse_rate": 1.0, "valid_calibration_n": 2,
                "brier_score": 0.1, "auroc": None,
            },
        }
        decision = RubricPromptComparisonReporter.decision(versions)
        assert decision["status"] == "insufficient_evidence"
        assert decision["reasons"] == ["undefined_auroc"]

        versions["reflective-v2"]["valid_calibration_n"] = 0
        decision = RubricPromptComparisonReporter.decision(versions)
        assert decision["status"] == "insufficient_evidence"
        assert "missing_valid_calibration" in decision["reasons"]

    def test_summary_preserves_insufficient_evidence_for_single_outcome_sample(self):
        tmp_path = self._make_tmp_path()
        harness = ComparisonHarness(tmp_path)
        assert harness.run() == 0

        summary = json.loads((harness.output / "summary.json").read_text())
        assert summary["metadata"]["evidence_status"] == "insufficient_evidence"
        assert summary["report"]["decision"]["status"] == "insufficient_evidence"
        assert "undefined_auroc" in summary["report"]["decision"]["reasons"]
        assert summary["metadata"]["experiment_ticket"] == 145
        assert summary["metadata"]["real_model_evidence"] is False

    def test_no_resume_refuses_to_overwrite_existing_journals(self):
        tmp_path = self._make_tmp_path()
        harness = ComparisonHarness(tmp_path)
        assert harness.run() == 0
        before = (harness.output / "prompt_responses.jsonl").read_bytes()

        code = harness.command().run([
            "--config", str(harness.config_path),
            "--model", "rubric-rlcr-step234",
            "--output", str(harness.output),
            "--no-resume",
        ])

        assert code == 2
        assert (harness.output / "prompt_responses.jsonl").read_bytes() == before
        assert len(harness.generator.requests) == 3

    def test_historical_reflective_v1_summary_remains_reportable(self):
        records = [
            {
                "model": "m", "dataset": "d", "example_id": f"e-{index}",
                "prompt_version": version, "prompt_hash": version,
                "confidence": 0.8, "outcome": outcome, "truncated": False,
                "response": "<analysis>1. a\n2. b\n3. c\n4. d</analysis><confidence>0.8</confidence>",
                "solve_segment": "answer",
            }
            for version in ("legacy-single-user-v1", "reflective-v1")
            for index, outcome in enumerate((0, 1))
        ]

        report = RubricPromptComparisonReporter().report(records)

        assert list(report["versions"]) == [
            "legacy-single-user-v1", "reflective-v1"
        ]
        assert report["decision"]["status"] == "retain_reflective"

    def test_missing_reflective_version_is_incomplete_not_a_key_error(self):
        records = [{
            "model": "m", "dataset": "d", "example_id": "e",
            "prompt_version": "legacy-single-user-v1", "prompt_hash": "h",
            "confidence": 0.8, "outcome": 1, "truncated": False,
            "response": "<analysis>1. a\n2. b\n3. c\n4. d</analysis><confidence>0.8</confidence>",
            "solve_segment": "answer",
        }]

        report = RubricPromptComparisonReporter().report(records)

        assert report["versions"]["legacy-single-user-v1"]["n"] == 1
        assert report["decision"]["status"] == "human_review"
        assert report["decision"]["reasons"] == ["incomplete_prompt_pairs"]

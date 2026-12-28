import tempfile
import unittest
from pathlib import Path
import json

import pytest

from cygnus.adapters.datasets import DatasetSpec
from cygnus.adapters.eval import (
    ConfidenceStrategyCatalog,
    EvaluationRun,
    GenerationSettings,
    ModelSpec,
    PaperConfidenceReader,
    PaperConfidenceStrategy,
    PaperEvaluation,
    RubricScoringStrategy,
)
from cygnus.adapters.judge import (
    ExactMatchJudge,
    JudgeCatalog,
    JudgePrompt,
    JudgeSettings,
    LlmCorrectnessJudge,
    MathCorrectnessJudge,
)
from cygnus.adapters.metrics import (
    EvaluationRow,
    JsonlEvaluationLog,
    JsonResultWriter,
    PaperSummary,
)
from cygnus.adapters.prompts import PaperPromptCatalog
from cygnus.adapters.scripted_scorer import ScriptedScorer
from cygnus.reward.calibration import Calibrator
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.rules import AnswerExtractor, OutcomeJudge
from tests.adapters.fakes import (
    ExampleDatasets,
    ScriptedGenerator,
    StaticDatasetLoader,
)

MODELS = (
    ModelSpec("RLCR-math", "org/rlcr", "tabc", "response"),
    ModelSpec("RLVR-math", "org/rlvr", "gen", "reask"),
)
DATASETS = (
    DatasetSpec(
        "MATH-500",
        "HuggingFaceH4/MATH-500",
        correctness="math",
        domain="id",
    ),
    DatasetSpec(
        "Big-Math-Digits",
        "mehuldamani/big-math-digits",
        correctness="math",
        domain="id",
    ),
)
TABC_RESPONSE = (
    "<think>3 + 4 = 7</think><answer>7</answer>"
    "<analysis>checked</analysis><confidence>0.9</confidence>"
)
GEN_RESPONSE = "<think>3 + 4 = 7</think><answer>7</answer>"


class RunHarness:
    """Builds the evaluation run with real collaborators and fake seams."""

    def run(
        self,
        tmp_path,
        run_metadata=None,
        models=MODELS,
        datasets=DATASETS,
        responses=None,
        examples=None,
    ):
        example_datasets = ExampleDatasets()
        if examples is None:
            examples = {
                "MATH-500": [example_datasets.make("m1")],
                "Big-Math-Digits": [example_datasets.make("b1")],
            }
        if responses is None:
            responses = [
                TABC_RESPONSE,
                TABC_RESPONSE,
                GEN_RESPONSE,
                "90",
                GEN_RESPONSE,
                "90",
            ]
        generator = ScriptedGenerator(responses)
        judge_catalog = JudgeCatalog(
            math_judge=MathCorrectnessJudge(
                AnswerExtractor(), OutcomeJudge()
            ),
            exact_judge=ExactMatchJudge(AnswerExtractor()),
            llm_judge=LlmCorrectnessJudge(
                generator=generator,
                prompt=JudgePrompt(),
                answer_extractor=AnswerExtractor(),
                settings=JudgeSettings(),
            ),
        )
        confidence_strategies = ConfidenceStrategyCatalog(
            paper_strategy=PaperConfidenceStrategy(
                PaperConfidenceReader(ConfidenceParser())
            ),
            rubric_strategy=RubricScoringStrategy(
                scorer=ScriptedScorer({}),
                confidence_parser=ConfidenceParser(),
                rubric=Rubric(),
            ),
        )
        evaluator = PaperEvaluation(
            generator=generator,
            judge_catalog=judge_catalog,
            confidence_strategies=confidence_strategies,
            calibrator=Calibrator(),
            prompt_catalog=PaperPromptCatalog(),
        )
        loader = StaticDatasetLoader(examples)
        run = EvaluationRun(
            evaluator=evaluator,
            dataset_loader=loader,
            example_log=JsonlEvaluationLog(tmp_path / "generations.jsonl"),
            result_writer=JsonResultWriter(tmp_path / "summary.json"),
        )
        rows = run.run(
            models,
            datasets,
            GenerationSettings(),
            run_metadata=run_metadata,
        )
        return rows, generator, loader, tmp_path


class TestRun(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_run_returns_one_row_per_model_and_dataset(self):
        tmp_path = self._tmp_path
        run_harness = RunHarness()
        rows, _, loader, _ = run_harness.run(tmp_path)

        assert [(row.model, row.dataset) for row in rows] == [
            ("RLCR-math", "MATH-500"),
            ("RLCR-math", "Big-Math-Digits"),
            ("RLVR-math", "MATH-500"),
            ("RLVR-math", "Big-Math-Digits"),
        ]
        assert [spec.name for spec, _ in loader.requests] == [
            "MATH-500",
            "Big-Math-Digits",
            "MATH-500",
            "Big-Math-Digits",
        ]

    def test_each_row_has_the_paper_result_columns(self):
        tmp_path = self._tmp_path
        run_harness = RunHarness()
        rows, _, _, _ = run_harness.run(tmp_path)

        for row in rows:
            assert row.n == 1
            assert row.accuracy == pytest.approx(1.0)
            assert row.auroc is None
            assert row.brier_score == pytest.approx(0.01)
            assert row.ece == pytest.approx(0.1)
            assert row.judge_parse_failures == 0

    def test_jsonl_log_keeps_one_audit_record_per_model_and_dataset(self):
        tmp_path = self._tmp_path
        run_harness = RunHarness()
        run_harness.run(tmp_path)

        lines = (
            (tmp_path / "generations.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        records = [json.loads(line) for line in lines]

        assert len(records) == 4
        assert {(record["model"], record["dataset"]) for record in records} == {
            ("RLCR-math", "MATH-500"),
            ("RLCR-math", "Big-Math-Digits"),
            ("RLVR-math", "MATH-500"),
            ("RLVR-math", "Big-Math-Digits"),
        }
        for record in records:
            assert record["example_id"] in {"m1", "b1"}
            assert record["outcome"] == 1
            assert record["confidence"] == pytest.approx(0.9)
            assert record["judge_status"] == "success"
            assert set(record) == {
                "model",
                "dataset",
                "example_id",
                "question",
                "response",
                "gold_answer",
                "outcome",
                "confidence",
                "parse_status",
                "reask_response",
                "judge_status",
                "candidate_answer",
                "answer_fallback",
            }

    def test_summary_json_has_metadata_result_rows_and_partition_averages(self):
        tmp_path = self._tmp_path
        run_harness = RunHarness()
        run_harness.run(
            tmp_path,
            run_metadata={
                "served_model": "rlcr-math",
                "base_url": "http://127.0.0.1:8000/v1",
            },
        )

        payload = json.loads(
            (tmp_path / "summary.json").read_text(encoding="utf-8")
        )

        assert payload["metadata"]["served_model"] == "rlcr-math"
        assert payload["metadata"]["base_url"] == "http://127.0.0.1:8000/v1"
        assert payload["metadata"]["models"] == [
            {
                "name": "RLCR-math",
                "model_id": "org/rlcr",
                "prompt_name": "tabc",
                "confidence_source": "response",
            },
            {
                "name": "RLVR-math",
                "model_id": "org/rlvr",
                "prompt_name": "gen",
                "confidence_source": "reask",
            },
        ]
        assert payload["metadata"]["datasets"][0]["dataset_id"] == (
            "HuggingFaceH4/MATH-500"
        )
        assert payload["metadata"]["generation"]["max_tokens"] == 4096
        assert payload["metadata"]["generation"]["max_model_len"] == 12288
        assert len(payload["results"]) == 4
        assert set(payload["results"][0]) == {
            "model",
            "dataset",
            "n",
            "accuracy",
            "auroc",
            "brier_score",
            "ece",
            "mean_confidence",
            "parse_failures",
            "reask_count",
            "judge_parse_failures",
        }
        summaries = {
            entry["model"]: entry
            for entry in payload["summary"]["models"]
        }
        for model_name in ("RLCR-math", "RLVR-math"):
            assert summaries[model_name]["id_average"]["datasets"] == 2
            assert summaries[model_name]["id_average"]["accuracy"] == (
                pytest.approx(1.0)
            )
            assert summaries[model_name]["id_average"]["brier_score"] == (
                pytest.approx(0.01)
            )
            assert summaries[model_name]["id_average"]["auroc"] is None
            assert summaries[model_name]["ood_average"] is None

    def test_summary_averages_id_and_ood_partitions_per_model(self):
        def row(dataset, accuracy, auroc, brier, ece):
            return EvaluationRow(
                model="m",
                dataset=dataset,
                n=10,
                accuracy=accuracy,
                auroc=auroc,
                brier_score=brier,
                ece=ece,
                mean_confidence=0.5,
                parse_failures=0,
                reask_count=0,
                judge_parse_failures=0,
            )

        rows = [
            row("A", 1.0, 0.9, 0.1, 0.2),
            row("B", 0.0, 0.5, 0.3, 0.4),
            row("C", 0.5, None, 0.2, 0.3),
        ]
        datasets = [
            DatasetSpec("A", "org/a", domain="id"),
            DatasetSpec("B", "org/b", domain="id"),
            DatasetSpec("C", "org/c", domain="ood"),
        ]

        summary = PaperSummary.from_rows(rows, datasets)
        id_average = summary.models[0].id_average
        ood_average = summary.models[0].ood_average

        assert id_average.datasets == 2
        assert id_average.accuracy == pytest.approx(0.5)
        assert id_average.auroc == pytest.approx(0.7)
        assert id_average.brier_score == pytest.approx(0.2)
        assert id_average.ece == pytest.approx(0.3)
        assert ood_average.datasets == 1
        assert ood_average.accuracy == pytest.approx(0.5)
        assert ood_average.auroc is None
        assert ood_average.brier_score == pytest.approx(0.2)
        assert ood_average.ece == pytest.approx(0.3)

    def test_run_routes_all_eight_benchmarks_and_aggregates_both_partitions(self):
        tmp_path = self._tmp_path
        run_harness = RunHarness()
        datasets = DATASETS + (
            DatasetSpec(
                "GSM8K", "openai/gsm8k", correctness="math", domain="id"
            ),
            DatasetSpec(
                "GPQA", "Idavidrein/gpqa", correctness="llm", domain="ood"
            ),
            DatasetSpec(
                "CommonsenseQA",
                "tau/commonsense_qa",
                correctness="llm",
                domain="ood",
            ),
            DatasetSpec(
                "HotPotQA",
                "hotpotqa/hotpot_qa",
                correctness="exact",
                domain="ood",
            ),
            DatasetSpec(
                "SimpleQA", "basicv8vc/SimpleQA", correctness="llm", domain="ood"
            ),
            DatasetSpec(
                "TriviaQA",
                "mandarjoshi/trivia_qa",
                correctness="llm",
                domain="ood",
            ),
        )
        example_factory = ExampleDatasets()
        examples = {
            dataset.name: [example_factory.make(f"example-{index}")]
            for index, dataset in enumerate(datasets)
        }
        responses = []
        for dataset in datasets:
            responses.append(TABC_RESPONSE)
            if dataset.correctness == "llm":
                responses.append("YES")

        rows, generator, _, _ = run_harness.run(
            tmp_path,
            models=(MODELS[0],),
            datasets=datasets,
            responses=responses,
            examples=examples,
        )

        assert [row.dataset for row in rows] == [
            dataset.name for dataset in datasets
        ]
        assert len(generator.requests) == 12
        assert all(row.accuracy == 1.0 for row in rows)
        payload = json.loads(
            (tmp_path / "summary.json").read_text(encoding="utf-8")
        )
        average = payload["summary"]["models"][0]
        assert average["id_average"]["datasets"] == 3
        assert average["ood_average"]["datasets"] == 5

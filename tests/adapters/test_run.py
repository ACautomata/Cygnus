import json

import pytest

from cygnus.adapters.data import DatasetSpec
from cygnus.adapters.eval import (
    EvaluationRun,
    GenerationSettings,
    MathEvaluation,
    ModelSpec,
    PaperConfidenceReader,
)
from cygnus.adapters.judge import MathCorrectnessJudge
from cygnus.adapters.metrics import JsonlEvaluationLog, JsonResultWriter
from cygnus.adapters.prompts import PaperPromptCatalog
from cygnus.reward.calibration import Calibrator
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rules import AnswerExtractor, OutcomeJudge, RewardFormula
from tests.adapters.fakes import (
    ExampleDatasets,
    ScriptedGenerator,
    StaticDatasetLoader,
)

MODELS = (
    ModelSpec("RLCR-math", "org/rlcr", "tabc"),
    ModelSpec("RLVR-math", "org/rlvr", "gen"),
)
DATASETS = (
    DatasetSpec("MATH-500", "HuggingFaceH4/MATH-500"),
    DatasetSpec("Big-Math-Digits", "mehuldamani/big-math-digits"),
)
TABC_RESPONSE = (
    "<think>3 + 4 = 7</think><answer>7</answer>"
    "<analysis>checked</analysis><confidence>0.9</confidence>"
)
GEN_RESPONSE = "<think>3 + 4 = 7</think><answer>7</answer>"


class RunHarness:
    """Builds the evaluation run with real collaborators and fake seams."""

    def run(self, tmp_path, run_metadata=None):
        example_datasets = ExampleDatasets()
        examples = {
            "MATH-500": [example_datasets.make("m1")],
            "Big-Math-Digits": [example_datasets.make("b1")],
        }
        generator = ScriptedGenerator(
            [TABC_RESPONSE, TABC_RESPONSE, GEN_RESPONSE, "90", GEN_RESPONSE, "90"]
        )
        evaluator = MathEvaluation(
            generator=generator,
            judge=MathCorrectnessJudge(AnswerExtractor(), OutcomeJudge()),
            confidence_reader=PaperConfidenceReader(ConfidenceParser()),
            calibrator=Calibrator(),
            reward_formula=RewardFormula(),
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
            MODELS,
            DATASETS,
            GenerationSettings(),
            run_metadata=run_metadata,
        )
        return rows, generator, loader, tmp_path


@pytest.fixture
def run_harness() -> RunHarness:
    return RunHarness()


def test_run_returns_one_row_per_model_and_dataset(run_harness, tmp_path):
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


def test_each_row_has_the_paper_result_columns(run_harness, tmp_path):
    rows, _, _, _ = run_harness.run(tmp_path)

    for row in rows:
        assert row.n == 1
        assert row.accuracy == pytest.approx(1.0)
        assert row.auroc is None
        assert row.brier_score == pytest.approx(0.01)
        assert row.ece == pytest.approx(0.1)


def test_jsonl_log_keeps_one_audit_record_per_model_and_dataset(
    run_harness, tmp_path
):
    run_harness.run(tmp_path)

    lines = (tmp_path / "generations.jsonl").read_text(encoding="utf-8").splitlines()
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
            "answer_fallback",
        }


def test_summary_json_has_metadata_and_result_rows(run_harness, tmp_path):
    run_harness.run(
        tmp_path,
        run_metadata={
            "served_model": "rlcr-math",
            "base_url": "http://127.0.0.1:8000/v1",
        },
    )

    payload = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))

    assert payload["metadata"]["served_model"] == "rlcr-math"
    assert payload["metadata"]["base_url"] == "http://127.0.0.1:8000/v1"
    assert payload["metadata"]["models"] == [
        {"name": "RLCR-math", "model_id": "org/rlcr", "prompt_name": "tabc"},
        {"name": "RLVR-math", "model_id": "org/rlvr", "prompt_name": "gen"},
    ]
    assert payload["metadata"]["datasets"][0]["dataset_id"] == (
        "HuggingFaceH4/MATH-500"
    )
    assert payload["metadata"]["generation"]["max_tokens"] == 4096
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
    }

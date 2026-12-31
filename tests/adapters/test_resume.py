"""Tests for the resumable evaluation journal."""

import unittest
import tempfile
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
from cygnus.adapters.generator import GenerationResponse
from cygnus.adapters.judge import (
    ExactMatchJudge,
    JudgeCatalog,
    JudgeStatus,
    MathCorrectnessJudge,
)
from cygnus.adapters.metrics import (
    ExampleEvaluation,
    JsonlEvaluationLog,
    JsonResultWriter,
)
from cygnus.adapters.prompts import PaperPromptCatalog
from cygnus.adapters.scripted_scorer import ScriptedScorer
from cygnus.reward.calibration import Calibrator
from cygnus.reward.model import ParseStatus
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.rules import AnswerExtractor, OutcomeJudge
from tests.adapters.fakes import (
    ExampleDatasets,
    ScriptedGenerator,
    StaticDatasetLoader,
)

MATH_500 = DatasetSpec("MATH-500", "HuggingFaceH4/MATH-500")
MODEL = ModelSpec("RLCR-math", "org/rlcr", "tabc")
TABC_RESPONSE = (
    "<think>3 + 4 = 7</think><answer>7</answer>"
    "<analysis>checked</analysis><confidence>0.9</confidence>"
)


class FailOnCallGenerator:
    """Generator double that raises on a chosen call index."""

    def __init__(self, responses, fail_at):
        self.responses = list(responses)
        self.fail_at = fail_at
        self.calls = 0

    def generate(self, request):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("endpoint failed")
        return GenerationResponse(text=self.responses.pop(0))


class ResumeScenario:
    def build_evaluator(self, generator):
        confidence_parser = ConfidenceParser()
        return PaperEvaluation(
            generator=generator,
            judge_catalog=JudgeCatalog(
                math_judge=MathCorrectnessJudge(
                    AnswerExtractor(), OutcomeJudge()
                ),
                exact_judge=ExactMatchJudge(AnswerExtractor()),
            ),
            confidence_strategies=ConfidenceStrategyCatalog(
                paper_strategy=PaperConfidenceStrategy(
                    PaperConfidenceReader(confidence_parser)
                ),
                rubric_strategy=RubricScoringStrategy(
                    scorer=ScriptedScorer({}),
                    confidence_parser=confidence_parser,
                    rubric=Rubric(),
                ),
            ),
            calibrator=Calibrator(),
            prompt_catalog=PaperPromptCatalog(),
        )

    def completed_record(self, example_id="m0", confidence=0.9):
        return ExampleEvaluation(
            model="RLCR-math",
            dataset="MATH-500",
            example_id=example_id,
            question=f"q{example_id[-1]}",
            response=TABC_RESPONSE,
            gold_answer="7",
            outcome=1,
            confidence=confidence,
            parse_status=ParseStatus.SUCCESS,
            reask_response=None,
            judge_status=JudgeStatus.SUCCESS,
            candidate_answer="7",
        )


scenario = ResumeScenario()


class ResumeHarness:
    """Runs one model x dataset pair over three examples with a journal."""

    def __init__(self, tmp_path, generator):
        example_datasets = ExampleDatasets()
        self.examples = [
            example_datasets.make(f"m{index}", f"q{index}", "7")
            for index in range(3)
        ]
        self.generator = generator
        self.log = JsonlEvaluationLog(tmp_path / "generations.jsonl")
        self.run = EvaluationRun(
            evaluator=scenario.build_evaluator(generator),
            dataset_loader=StaticDatasetLoader({"MATH-500": self.examples}),
            example_log=self.log,
            result_writer=JsonResultWriter(tmp_path / "summary.json"),
        )

    def run_pair(self, **kwargs):
        return self.run.run(
            [MODEL],
            [MATH_500],
            GenerationSettings(),
            **kwargs,
        )


class TestResume(unittest.TestCase):
    def _tmp_path(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_run_only_generates_records_missing_from_the_journal(self):
        tmp_path = self._tmp_path()
        harness = ResumeHarness(
            tmp_path, ScriptedGenerator([TABC_RESPONSE, TABC_RESPONSE])
        )
        harness.log.append(scenario.completed_record("m0"))

        rows = harness.run_pair()

        assert len(harness.generator.requests) == 2
        assert rows[0].n == 3
        assert rows[0].accuracy == pytest.approx(1.0)
        assert [record.example_id for record in harness.log.load()] == [
            "m0",
            "m1",
            "m2",
        ]

    def test_run_keeps_completed_records_when_a_later_example_fails(self):
        tmp_path = self._tmp_path()
        failing = FailOnCallGenerator([TABC_RESPONSE], fail_at=2)
        harness = ResumeHarness(tmp_path, failing)

        with pytest.raises(RuntimeError, match="endpoint failed"):
            harness.run_pair()

        assert [record.example_id for record in harness.log.load()] == ["m0"]

        resumed = ResumeHarness(
            tmp_path, ScriptedGenerator([TABC_RESPONSE, TABC_RESPONSE])
        )
        rows = resumed.run_pair()

        assert rows[0].n == 3
        assert [record.example_id for record in resumed.log.load()] == [
            "m0",
            "m1",
            "m2",
        ]

    def test_run_keeps_the_summary_of_completed_pairs_when_a_pair_fails(self):
        tmp_path = self._tmp_path()
        example_datasets = ExampleDatasets()
        math_examples = [
            example_datasets.make(f"m{index}", f"q{index}", "7")
            for index in range(2)
        ]
        gsm_examples = [
            example_datasets.make(f"g{index}", f"q{index}", "7")
            for index in range(2)
        ]
        failing = FailOnCallGenerator([TABC_RESPONSE, TABC_RESPONSE], fail_at=3)
        run = EvaluationRun(
            evaluator=scenario.build_evaluator(failing),
            dataset_loader=StaticDatasetLoader(
                {
                    "MATH-500": math_examples,
                    "GSM8K": gsm_examples,
                }
            ),
            example_log=JsonlEvaluationLog(tmp_path / "generations.jsonl"),
            result_writer=JsonResultWriter(tmp_path / "summary.json"),
        )

        with pytest.raises(RuntimeError, match="endpoint failed"):
            run.run(
                [MODEL],
                [MATH_500, DatasetSpec("GSM8K", "openai/gsm8k")],
                GenerationSettings(),
            )

        summary = json.loads(
            (tmp_path / "summary.json").read_text(encoding="utf-8")
        )
        assert [row["dataset"] for row in summary["results"]] == ["MATH-500"]
        assert summary["results"][0]["n"] == 2

    def test_run_without_resume_rewrites_the_journal(self):
        tmp_path = self._tmp_path()
        harness = ResumeHarness(
            tmp_path,
            ScriptedGenerator([TABC_RESPONSE, TABC_RESPONSE, TABC_RESPONSE]),
        )
        harness.log.append(scenario.completed_record("m0", confidence=0.1))

        rows = harness.run_pair(resume=False)

        assert rows[0].n == 3
        assert rows[0].mean_confidence == pytest.approx(0.9)
        records = harness.log.load()
        assert [record.example_id for record in records] == ["m0", "m1", "m2"]
        assert all(record.confidence == pytest.approx(0.9) for record in records)

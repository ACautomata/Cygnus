import unittest
import threading
import time

import pytest

from cygnus.adapters.datasets import DatasetSpec
from cygnus.adapters.eval import (
    ConfidenceStrategyCatalog,
    GenerationSettings,
    ModelSpec,
    PaperAnswerFallback,
    PaperConfidenceReader,
    PaperConfidenceStrategy,
    PaperEvaluation,
    RubricScoringStrategy,
)
from cygnus.adapters.generator import GenerationResponse
from cygnus.adapters.judge import (
    ExactMatchJudge,
    JudgeCatalog,
    JudgePrompt,
    JudgeSettings,
    JudgeStatus,
    LlmCorrectnessJudge,
    MathCorrectnessJudge,
)
from cygnus.adapters.prompts import PaperPromptCatalog
from cygnus.adapters.scripted_scorer import ScriptedScorer
from cygnus.reward.calibration import Calibrator
from cygnus.reward.model import ParseStatus
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rules import AnswerExtractor, OutcomeJudge
from cygnus.reward.rubric import Rubric
from tests.adapters.fakes import ExampleDatasets, ScriptedGenerator

SETTINGS = GenerationSettings()
CATALOG = PaperPromptCatalog()
MATH_DATASET = DatasetSpec(
    name="MATH-500",
    dataset_id="HuggingFaceH4/MATH-500",
    correctness="math",
    domain="id",
)


class EvaluationHarness:
    """Builds the evaluation use case with its real collaborators."""

    def make_evaluator(self, generator, scorer_script=None):
        llm_judge = LlmCorrectnessJudge(
            generator=generator,
            prompt=JudgePrompt(),
            answer_extractor=AnswerExtractor(),
            settings=JudgeSettings(),
        )
        judge_catalog = JudgeCatalog(
            math_judge=MathCorrectnessJudge(AnswerExtractor(), OutcomeJudge()),
            exact_judge=ExactMatchJudge(AnswerExtractor()),
            llm_judge=llm_judge,
        )
        confidence_strategies = ConfidenceStrategyCatalog(
            paper_strategy=PaperConfidenceStrategy(
                PaperConfidenceReader(ConfidenceParser())
            ),
            rubric_strategy=RubricScoringStrategy(
                scorer=ScriptedScorer(scorer_script or {}),
                confidence_parser=ConfidenceParser(),
                rubric=Rubric(),
            ),
        )
        return PaperEvaluation(
            generator=generator,
            judge_catalog=judge_catalog,
            confidence_strategies=confidence_strategies,
            calibrator=Calibrator(),
            prompt_catalog=CATALOG,
            answer_fallback=PaperAnswerFallback(AnswerExtractor()),
        )

    def evaluate(
        self,
        responses,
        prompt_name,
        examples,
        model_name="RLCR-math",
        dataset=MATH_DATASET,
        confidence_source="response",
        scorer_script=None,
    ):
        generator = ScriptedGenerator(responses)
        evaluator = self.make_evaluator(generator, scorer_script)
        outcome = evaluator.evaluate(
            ModelSpec(
                name=model_name,
                model_id="org/model",
                prompt_name=prompt_name,
                confidence_source=confidence_source,
            ),
            dataset,
            examples,
            SETTINGS,
        )
        return generator, outcome


class DelayedGenerator:
    """Generator double that reports how many requests overlap in time."""

    def __init__(self, delay=0.02):
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def generate(self, request):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        with self._lock:
            self.active -= 1
        return GenerationResponse(
            text=(
                "<think>3 + 4 = 7</think><answer>7</answer>"
                "<analysis>checked</analysis><confidence>0.8</confidence>"
            )
        )


class FinishReasonGenerator:
    """Generator double that reports a finish reason for each completion."""

    def __init__(self, text, finish_reason):
        self.text = text
        self.finish_reason = finish_reason
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return GenerationResponse(
            text=self.text,
            finish_reason=self.finish_reason,
        )


class TestEval(unittest.TestCase):
    def _evaluation_harness(self) -> EvaluationHarness:
        return EvaluationHarness()

    def _example_datasets(self) -> ExampleDatasets:
        return ExampleDatasets()

    def test_rlcr_uses_tabc_and_reads_confidence_from_the_response(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        response = (
            "<think>3 + 4 = 7</think><answer>7</answer>"
            "<analysis>checked</analysis><confidence>0.8</confidence>"
        )
        generator, outcome = evaluation_harness.evaluate(
            [response],
            "tabc",
            [example_datasets.make()],
        )

        assert len(generator.requests) == 1
        request = generator.requests[0]
        assert request.messages[0].content == CATALOG.eval_prompt("tabc").system_prompt
        assert request.temperature == 0.0
        assert request.max_tokens == 4096

        record = outcome.records[0]
        assert record.confidence == pytest.approx(0.8)
        assert record.parse_status is ParseStatus.SUCCESS
        assert record.outcome == 1
        assert record.reask_response is None
        assert record.judge_status is JudgeStatus.SUCCESS
        assert record.candidate_answer == "7"

    def test_rlvr_uses_gen_then_asks_confidence_after_the_answer(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        solve_response = "<think>3 + 4 = 7</think><answer>7</answer>"
        generator, outcome = evaluation_harness.evaluate(
            [solve_response, "80"],
            "gen",
            [example_datasets.make()],
            model_name="RLVR-math",
            confidence_source="reask",
        )

        assert len(generator.requests) == 2
        first, second = generator.requests
        assert first.messages[0].content == CATALOG.eval_prompt("gen").system_prompt
        assert first.max_tokens == 4096

        assert second.continue_final_message is True
        assert second.temperature == 0.0
        assert second.max_tokens == 20
        assert second.messages[-1].role == "assistant"
        assert second.messages[-1].content == (
            solve_response + ConfidenceParser.REASK_PROMPT
        )

        record = outcome.records[0]
        assert record.confidence == pytest.approx(0.8)
        assert record.parse_status is ParseStatus.REASKED_SUCCESS
        assert record.reask_response == "80"
        assert record.outcome == 1

    def test_rlcr_missing_confidence_tag_is_reasked_once(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        response = "<think>3 + 4 = 7</think><answer>7</answer>"
        generator, outcome = evaluation_harness.evaluate(
            [response, "I would say 60."],
            "tabc",
            [example_datasets.make()],
        )

        assert len(generator.requests) == 2
        record = outcome.records[0]
        assert record.confidence == pytest.approx(0.6)
        assert record.parse_status is ParseStatus.REASKED_SUCCESS
        assert record.reask_response == "I would say 60."

    def test_invalid_confidence_tag_is_not_reasked_and_defaults_to_zero(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        response = (
            "<think>3 + 4 = 7</think><answer>7</answer>"
            "<analysis>checked</analysis><confidence>high</confidence>"
        )
        generator, outcome = evaluation_harness.evaluate(
            [response],
            "tabc",
            [example_datasets.make()],
        )

        assert len(generator.requests) == 1
        record = outcome.records[0]
        assert record.confidence == 0.0
        assert record.parse_status is ParseStatus.FAILED
        assert outcome.row.brier_score == pytest.approx(1.0)

    def test_result_row_reuses_the_calibration_metrics(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        responses = [
            "<think>3 + 4 = 7</think><answer>7</answer>"
            "<analysis>checked</analysis><confidence>0.9</confidence>",
            "<think>3 + 4 = 8</think><answer>8</answer>"
            "<analysis>checked</analysis><confidence>0.4</confidence>",
        ]
        _, outcome = evaluation_harness.evaluate(
            responses,
            "tabc",
            [
                example_datasets.make("e1", gold_answer="7"),
                example_datasets.make("e2", gold_answer="7"),
            ],
        )

        row = outcome.row
        assert row.n == 2
        assert row.accuracy == pytest.approx(0.5)
        assert row.auroc == pytest.approx(1.0)
        assert row.brier_score == pytest.approx(0.085)
        assert row.ece == pytest.approx(0.25)
        assert row.mean_confidence == pytest.approx(0.65)
        assert row.parse_failures == 0
        assert row.reask_count == 0
        assert row.judge_parse_failures == 0

    def test_records_keep_the_inputs_needed_for_audit(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        response = (
            "<think>3 + 4 = 7</think><answer>7</answer>"
            "<analysis>checked</analysis><confidence>0.8</confidence>"
        )
        _, outcome = evaluation_harness.evaluate(
            [response],
            "tabc",
            [example_datasets.make("MATH-500:12")],
        )

        record = outcome.records[0]
        assert record.example_id == "MATH-500:12"
        assert record.question == "What is 3 + 4?"
        assert record.gold_answer == "7"
        assert record.response == response
        assert record.outcome == 1
        assert record.candidate_answer == "7"

    def test_rubric_confidence_uses_the_policy_scoring_segment(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        solve_response = "<think>3 + 4 = 7</think><answer>7</answer>"
        scorer_script = {
            "e1": {"score": ("<analysis>checked</analysis><confidence>0.6</confidence>")}
        }
        generator, outcome = evaluation_harness.evaluate(
            [solve_response],
            "gen",
            [example_datasets.make("e1")],
            model_name="rubric-rlcr",
            confidence_source="rubric",
            scorer_script=scorer_script,
        )

        assert len(generator.requests) == 1
        assert (
            generator.requests[0].messages[0].content
            == CATALOG.eval_prompt("gen").system_prompt
        )
        record = outcome.records[0]
        assert record.confidence == pytest.approx(0.6)
        assert record.parse_status is ParseStatus.SUCCESS
        assert record.outcome == 1
        assert record.reask_response is None

    def test_llm_judged_dataset_counts_a_parse_failure(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        response = (
            "<think>3 + 4 = 7</think><answer>7</answer>"
            "<analysis>checked</analysis><confidence>0.8</confidence>"
        )
        dataset = DatasetSpec(
            name="GPQA",
            dataset_id="Idavidrein/gpqa",
            correctness="llm",
            domain="ood",
        )
        generator, outcome = evaluation_harness.evaluate(
            [response, "MAYBE"],
            "tabc",
            [example_datasets.make("g1")],
            dataset=dataset,
        )

        assert len(generator.requests) == 2
        judge_request = generator.requests[1]
        assert "private reasoning" not in judge_request.messages[1].content
        assert judge_request.messages[1].content.endswith("Model Generated Answer: 7\n")
        assert outcome.records[0].judge_status is JudgeStatus.FAILED
        assert outcome.records[0].outcome == 0
        assert outcome.row.judge_parse_failures == 1

    def test_exact_match_dataset_uses_the_normalized_answer(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        response = (
            "<think>checked</think><answer>The Eiffel Tower!</answer>"
            "<analysis>checked</analysis><confidence>0.8</confidence>"
        )
        dataset = DatasetSpec(
            name="HotPotQA",
            dataset_id="hotpotqa/hotpot_qa",
            correctness="exact",
            domain="ood",
        )
        _, outcome = evaluation_harness.evaluate(
            [response],
            "tabc",
            [example_datasets.make("h1", gold_answer="eiffel tower")],
            dataset=dataset,
        )

        assert outcome.records[0].outcome == 1
        assert outcome.records[0].judge_status is JudgeStatus.SUCCESS

    def test_evaluate_stream_keeps_dataset_order_and_judges_under_concurrency(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        examples = [
            example_datasets.make(f"e{index}", gold_answer="7") for index in range(8)
        ]
        generator = DelayedGenerator(delay=0.02)
        evaluator = evaluation_harness.make_evaluator(generator)

        records = list(
            evaluator.evaluate_stream(
                ModelSpec(
                    name="RLCR-math",
                    model_id="org/model",
                    prompt_name="tabc",
                ),
                MATH_DATASET,
                examples,
                SETTINGS,
                concurrency=4,
            )
        )

        assert [record.example_id for record in records] == [
            f"e{index}" for index in range(8)
        ]
        assert generator.max_active >= 2
        assert all(record.outcome == 1 for record in records)

    def test_missing_answer_triggers_the_paper_answer_fallback(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        solve_response = "<think>3 + 4 = 7</think>"
        generator, outcome = evaluation_harness.evaluate(
            [solve_response, "7", "80"],
            "gen",
            [example_datasets.make()],
            model_name="RLVR-math",
            confidence_source="reask",
        )

        assert len(generator.requests) == 3
        fallback = generator.requests[1]
        assert fallback.continue_final_message is True
        assert fallback.temperature == 0.0
        assert fallback.max_tokens == 50
        assert fallback.messages[-1].role == "assistant"
        assert fallback.messages[-1].content == (
            solve_response + PaperAnswerFallback.PROMPT
        )

        record = outcome.records[0]
        assert record.outcome == 1
        assert record.answer_fallback == "7"
        assert record.response == solve_response + "<answer> 7 </answer>"

    def test_empty_answer_tag_triggers_the_paper_answer_fallback(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        solve_response = "<think>3 + 4 = 7</think><answer> </answer>"
        generator, outcome = evaluation_harness.evaluate(
            [solve_response, "12", "50"],
            "gen",
            [example_datasets.make(gold_answer="12")],
            model_name="RLVR-math",
            confidence_source="reask",
        )

        assert len(generator.requests) == 3
        assert outcome.records[0].outcome == 1
        assert outcome.records[0].answer_fallback == "12"

    def test_present_answer_does_not_trigger_the_answer_fallback(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        solve_response = "<think>3 + 4 = 7</think><answer>7</answer>"
        generator, outcome = evaluation_harness.evaluate(
            [solve_response, "80"],
            "gen",
            [example_datasets.make()],
            model_name="RLVR-math",
            confidence_source="reask",
        )

        assert len(generator.requests) == 2
        assert outcome.records[0].answer_fallback is None

    def test_truncated_completion_is_recorded_without_dropping_the_example(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        example = example_datasets.make("h1", question="q", gold_answer="Paris")
        dataset = DatasetSpec(
            "HotPotQA-Modified",
            "mehuldamani/hotpot_qa",
            correctness="exact",
            domain="ood",
        )
        generator = FinishReasonGenerator("<think>cut off", finish_reason="length")
        evaluator = evaluation_harness.make_evaluator(generator)

        records = list(
            evaluator.evaluate_stream(
                ModelSpec(
                    name="rubric-rlcr",
                    model_id="checkpoint",
                    prompt_name="gen",
                    confidence_source="reask",
                ),
                dataset,
                [example],
                SETTINGS,
            )
        )

        assert len(records) == 1
        record = records[0]
        assert record.finish_reason == "length"
        assert record.truncated is True
        payload = record.as_dict()
        assert payload["finish_reason"] == "length"
        assert payload["truncated"] is True

    def test_untruncated_completion_records_the_chosen_stop_reason(self):
        evaluation_harness = self._evaluation_harness()
        example_datasets = self._example_datasets()
        example = example_datasets.make("h1", question="q", gold_answer="Paris")
        dataset = DatasetSpec(
            "HotPotQA-Modified",
            "mehuldamani/hotpot_qa",
            correctness="exact",
            domain="ood",
        )
        generator = FinishReasonGenerator(
            "<think>ok</think><answer>Paris</answer>",
            finish_reason="stop",
        )
        evaluator = evaluation_harness.make_evaluator(generator)

        record = next(
            evaluator.evaluate_stream(
                ModelSpec(
                    name="rubric-rlcr",
                    model_id="checkpoint",
                    prompt_name="gen",
                    confidence_source="reask",
                ),
                dataset,
                [example],
                SETTINGS,
            )
        )

        assert record.finish_reason == "stop"
        assert record.truncated is False
        assert record.as_dict()["truncated"] is False

"""Tests for the paired dual-path confidence evaluation seam."""

import unittest
import tempfile
import json
import re
import threading
import time
from pathlib import Path

import pytest

from cygnus.adapters.datasets import DatasetSpec, EvalExample
from cygnus.adapters.eval import (
    EvaluationConfigLoader,
    GenerationSettings,
    ModelSpec,
)
from cygnus.adapters.generator import GenerationRequest, GenerationResponse
from cygnus.adapters.judge import (
    JudgeCatalog,
    JudgeStatus,
    Judgement,
)
from cygnus.adapters.paired_eval import PairedEvaluationRun
from cygnus.adapters.paired_report import PairedSummaryReport
from cygnus.adapters.paired_records import (
    ConfidencePairing,
    ConfidenceRecord,
    JsonlRecordLog,
    SolveSegmentRecord,
)
from cygnus.adapters.prompts import GEN_PROMPT, PaperPromptCatalog
from cygnus.reward.confidence_paths import (
    ConfidenceRequest,
    ConfidenceRequestPath,
    ReflectiveTrainingPromptBuilder,
    UserFollowupRequestBuilder,
)
from cygnus.reward.model import ParseStatus, RolloutRecord
from cygnus.reward.reflective import ReflectiveRubric
from tests.adapters.fakes import StaticDatasetLoader

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = GenerationSettings()
CATALOG = PaperPromptCatalog()
MODEL = ModelSpec(
    name="rubric-rlcr-st",
    model_id="org/checkpoint-234",
    prompt_name="gen",
    confidence_source="rubric",
)
DATASET = DatasetSpec(
    name="MATH-500",
    dataset_id="HuggingFaceH4/MATH-500",
    correctness="math",
    domain="id",
)
ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


class ScriptedResponseGenerator:
    """Generator double returning scripted responses and recording requests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("ScriptedResponseGenerator ran out of responses")
        item = self.responses.pop(0)
        if isinstance(item, GenerationResponse):
            return item
        return GenerationResponse(text=item)


class ThreadedResponseGenerator:
    """Thread-safe generator double keyed by request kind and question.

    It records the maximum number of concurrent ``generate`` calls so a test
    can observe that generation really runs in a thread pool, and it can delay
    one question so completion order differs from dataset order.
    """

    def __init__(self, responses, delays=None):
        self.responses = dict(responses)
        self.delays = dict(delays or {})
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        kind, question = self.classify(request)
        with self.lock:
            self.requests.append(request)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            delay = self.delays.get(question, 0.0)
            if delay:
                time.sleep(delay)
            return GenerationResponse(text=self.responses[(kind, question)])
        finally:
            with self.lock:
                self.active -= 1

    def classify(self, request: GenerationRequest):
        messages = request.messages
        if len(messages) == 2 and messages[1].content.startswith(
            "\n\nPROBLEM: "
        ):
            question = messages[1].content.strip()[len("PROBLEM: "):].strip()
            return "solve", question
        if len(messages) == 2:
            question = messages[1].content.split(
                "Original question:\n", 1
            )[1].split("\n\n", 1)[0]
            return "training", question
        question = messages[1].content.strip()[len("PROBLEM: "):].strip()
        return "followup", question


class RefusingGenerator:
    """Generator double that fails if any generation is attempted."""

    def __init__(self):
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        raise AssertionError("no generation expected on a complete resume")


class AnswerJudge:
    """Deterministic judge comparing the last <answer> tag to the gold answer."""

    def __init__(self):
        self.thread_ids: list[int] = []

    def judge(self, question, gold_answer, response) -> Judgement:
        self.thread_ids.append(threading.get_ident())
        matches = ANSWER_PATTERN.findall(response)
        answer = matches[-1].strip() if matches else None
        return Judgement(
            correct=answer == gold_answer,
            status=JudgeStatus.SUCCESS,
            candidate_answer=answer,
        )


class OtherPromptVersionBuilder:
    """Builder double that changes only the recorded rubric version."""

    def __init__(self):
        self.inner = ReflectiveTrainingPromptBuilder()

    def build(self, record):
        request = self.inner.build(record)
        return ConfidenceRequest(
            path=request.path,
            messages=request.messages,
            rubric_version="training-prompt-other-v1",
            prompt_hash=request.prompt_hash,
            confidence_target=request.confidence_target,
        )


class PairedHarness:
    """Builds the paired evaluation runner with deterministic collaborators."""

    def __init__(self, tmp_path: Path, examples=None):
        self.output_dir = tmp_path / "paired"
        self.examples = examples or [
            EvalExample(example_id="MATH-500:0", question="What is 3 + 4?", gold_answer="7"),
            EvalExample(example_id="MATH-500:1", question="What is 4 + 5?", gold_answer="9"),
        ]
        self.loader = StaticDatasetLoader({DATASET.name: self.examples})
        self.judge_catalog = JudgeCatalog(
            math_judge=AnswerJudge(),
            exact_judge=AnswerJudge(),
        )
        self.builder = ReflectiveTrainingPromptBuilder()

    def run(
        self,
        generator,
        settings=SETTINGS,
        resume=True,
        model=MODEL,
        dataset=DATASET,
        builder=None,
        concurrency=1,
    ):
        runner = PairedEvaluationRun(
            generator=generator,
            judge_catalog=self.judge_catalog,
            prompt_catalog=CATALOG,
            training_prompt_builder=builder or self.builder,
            output_dir=self.output_dir,
        )
        return runner.run(
            models=[model],
            datasets=[dataset],
            dataset_loader=self.loader,
            settings=settings,
            resume=resume,
            concurrency=concurrency,
        )

    def solve_records(self):
        return [
            SolveSegmentRecord.from_dict(payload)
            for payload in JsonlRecordLog(
                self.output_dir / "solve_segments.jsonl"
            ).load()
        ]

    def confidence_records(self):
        return [
            ConfidenceRecord.from_dict(payload)
            for payload in JsonlRecordLog(
                self.output_dir / "confidence_records.jsonl"
            ).load()
        ]

    def summary(self):
        return json.loads(
            (self.output_dir / "summary.json").read_text(encoding="utf-8")
        )


class PairedEvaluationFixture:
    """Deterministic construction for this module's external-contract tests."""

    def scoring_response(self, confidence):
        """A training-gate-compliant training-prompt scoring response."""
        return (
            "<analysis>\n"
            "1. Uncertain reasoning: the steps are clear and direct.\n"
            "2. Calculation fidelity: the arithmetic checks out.\n"
            "3. Independent verification: a second method agrees.\n"
            "4. Answer alignment: the answer matches the question.\n"
            "</analysis>\n"
            f"<confidence>{confidence}</confidence>"
        )

    def full_script(self):
        return [
            "Let me add. 3 + 4 = 7. <answer>7</answer>",
            PairedEvaluationFixture().scoring_response(0.8),
            "I checked the addition. <confidence>0.6</confidence>",
            "Thinking. 4 + 5 = 5. <answer>5</answer>",
            PairedEvaluationFixture().scoring_response(0.2),
            "Actually the answer is 9. <confidence>0.4</confidence>",
        ]


class TestPairedEval(unittest.TestCase):
    def _tmp_path(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_paired_config_2048_budget_reaches_requests_summary_and_report(self):
        tmp_path = self._tmp_path()
        config = EvaluationConfigLoader().load(
            ROOT / "configs" / "eval" / "rubric-rlcr-st-paired.json"
        )
        harness = PairedHarness(tmp_path)
        generator = ScriptedResponseGenerator(PairedEvaluationFixture().full_script())

        harness.run(generator, settings=config.generation)

        assert len(generator.requests) == 6
        confidence_requests = generator.requests[1::3] + generator.requests[2::3]
        assert len(confidence_requests) == 4
        assert all(req.max_tokens == 2048 for req in confidence_requests)
        summary = harness.summary()
        assert summary["metadata"]["generation"]["rubric_max_tokens"] == 2048
        records = harness.confidence_records()
        assert len(records) == 4
        assert all(record.max_tokens == 2048 for record in records)
        audit_rows = [
            json.loads(line)
            for line in (harness.output_dir / "request_audit.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert len(audit_rows) == 4
        assert all(row["max_tokens"] == 2048 for row in audit_rows)
        rendered = PairedSummaryReport.load(
            harness.output_dir / "summary.json"
        ).render()
        assert "rubric_max_tokens=2048" in rendered

    def test_both_paths_record_parse_failure_without_fabricating_001(self):
        tmp_path = self._tmp_path()
        fixture = PairedEvaluationFixture()
        script = [
            GenerationResponse(
                text="3 + 4 = 7. <answer>7</answer>", finish_reason="stop"
            ),
            GenerationResponse(
                text="<analysis>\n1. **Uncertain Reasoning Steps**: 3 + 4...",
                finish_reason="length",
            ),
            GenerationResponse(
                text="</analysis>\n<confidence", finish_reason="stop"
            ),
            GenerationResponse(
                text="4 + 5 = 5. <answer>5</answer>", finish_reason="stop"
            ),
            GenerationResponse(
                text=fixture.scoring_response(0.8), finish_reason="stop"
            ),
            GenerationResponse(
                text="Checked. <confidence>0.6</confidence>", finish_reason="stop"
            ),
        ]
        harness = PairedHarness(tmp_path)
        generator = ScriptedResponseGenerator(script)

        pairs = harness.run(generator, settings=GenerationSettings(rubric_max_tokens=2048))

        assert len(pairs) == 2
        assert all(pair.complete for pair in pairs)
        records = harness.confidence_records()
        assert len(records) == 4
        first_train, first_follow, second_train, second_follow = records
        for failed in (first_train, first_follow):
            assert failed.parse_status is ParseStatus.FAILED
            assert failed.confidence is None
            assert failed.confidence != 0.01
            assert failed.parse_failure is not None
            assert failed.max_tokens == 2048
        assert first_train.truncated is True
        assert first_train.parse_failure == "truncated"
        assert first_train.finish_reason == "length"
        assert first_follow.truncated is False
        assert first_follow.parse_failure == "missing_confidence"
        assert second_train.parse_status is ParseStatus.SUCCESS
        assert second_train.confidence == 0.8
        assert second_follow.parse_status is ParseStatus.SUCCESS
        assert second_follow.confidence == 0.6

        audit_rows = [
            json.loads(line)
            for line in (harness.output_dir / "request_audit.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert len(audit_rows) == 4
        for row in audit_rows[:2]:
            assert row["parse_status"] == "failed"
            assert row["confidence"] is None
            assert row["parse_failure"] is not None
        assert audit_rows[0]["response"] == "<analysis>\n1. **Uncertain Reasoning Steps**: 3 + 4..."
        assert audit_rows[0]["truncated"] is True
        assert audit_rows[1]["response"] == "</analysis>\n<confidence"
        summary = harness.summary()
        assert summary["pairing"]["complete_pairs"] == 2
        by_path = {
            row["request_path"]: row for row in summary["report"]["path_rows"]
        }
        assert by_path["training_prompt"]["parse_failures"] == 0
        assert by_path["training_prompt"]["truncated_count"] == 1
        assert by_path["user_followup"]["parse_failures"] == 1
        assert by_path["user_followup"]["truncated_count"] == 0

    def test_one_solve_feeds_both_confidence_paths_with_shared_outcome(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(tmp_path)
        generator = ScriptedResponseGenerator(PairedEvaluationFixture().full_script())

        pairs = harness.run(generator)

        assert len(generator.requests) == 6
        solve_requests = generator.requests[0::3]
        training_requests = generator.requests[1::3]
        followup_requests = generator.requests[2::3]
        for index, example in enumerate(harness.examples):
            assert solve_requests[index].messages == CATALOG.eval_prompt("gen").messages(
                example.question
            )
            assert solve_requests[index].temperature == 0.0
            assert solve_requests[index].seed == 42
            assert solve_requests[index].max_tokens == SETTINGS.max_tokens
            record = RolloutRecord(
                rollout_id=example.example_id,
                group_id=DATASET.name,
                question=example.question,
                solve_segment=harness.solve_records()[index].solve_segment,
                gold_answer=example.gold_answer,
            )
            expected_training = harness.builder.build(record)
            expected_followup = UserFollowupRequestBuilder().build(record, GEN_PROMPT)
            assert [
                (turn.role, turn.content) for turn in training_requests[index].messages
            ] == [(turn.role, turn.content) for turn in expected_training.messages]
            assert [
                (turn.role, turn.content) for turn in followup_requests[index].messages
            ] == [(turn.role, turn.content) for turn in expected_followup.messages]
            for request in (training_requests[index], followup_requests[index]):
                assert request.temperature == 0.0
                assert request.seed == 42
                assert request.max_tokens == SETTINGS.rubric_max_tokens

        solves = harness.solve_records()
        assert [record.outcome for record in solves] == [1, 0]
        assert [record.solve_segment for record in solves] == [
            "Let me add. 3 + 4 = 7. <answer>7</answer>",
            "Thinking. 4 + 5 = 5. <answer>5</answer>",
        ]
        assert all(record.truncated is False for record in solves)

        confidences = harness.confidence_records()
        assert len(confidences) == 4
        assert [record.request_path for record in confidences] == [
            ConfidenceRequestPath.TRAINING_PROMPT,
            ConfidenceRequestPath.USER_FOLLOWUP,
            ConfidenceRequestPath.TRAINING_PROMPT,
            ConfidenceRequestPath.USER_FOLLOWUP,
        ]
        assert [record.confidence for record in confidences] == [0.8, 0.6, 0.2, 0.4]
        assert all(record.parse_status is ParseStatus.SUCCESS for record in confidences)
        assert all(record.truncated is False for record in confidences)
        assert all(record.temperature == 0.0 and record.seed == 42 for record in confidences)
        assert confidences[0].rubric_version == ReflectiveRubric.VERSION
        assert confidences[1].rubric_version is None
        assert confidences[0].prompt_hash == harness.builder.build(
            RolloutRecord(
                rollout_id="MATH-500:0",
                group_id=DATASET.name,
                question=harness.examples[0].question,
                solve_segment=solves[0].solve_segment,
                gold_answer=harness.examples[0].gold_answer,
            ),
        ).prompt_hash

        assert len(pairs) == 2
        assert pairs[0].complete
        assert pairs[0].outcome == 1
        assert pairs[0].training_prompt.confidence == 0.8
        assert pairs[0].user_followup.confidence == 0.6
        assert pairs[1].outcome == 0
        assert pairs[1].solve_segment == solves[1].solve_segment
        assert pairs[1].training_prompt.confidence == 0.2
        assert pairs[1].user_followup.confidence == 0.4
        assert pairs[1].user_followup.response == (
            "Actually the answer is 9. <confidence>0.4</confidence>"
        )

        summary = harness.summary()
        assert summary["metadata"]["request_paths"] == [
            "training_prompt",
            "user_followup",
        ]
        assert summary["pairing"]["total_pairs"] == 2
        assert summary["pairing"]["complete_pairs"] == 2
        assert len(summary["pairs"]) == 2
        assert summary["pairs"][0]["training_prompt"]["confidence"] == 0.8
        assert summary["pairs"][0]["user_followup"]["confidence"] == 0.6

    def test_followup_response_cannot_replace_the_saved_answer_or_outcome(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(
            tmp_path,
            examples=[
                EvalExample(
                    example_id="MATH-500:0",
                    question="What is 4 + 5?",
                    gold_answer="9",
                )
            ],
        )
        generator = ScriptedResponseGenerator(
            [
                "Reasoning. <answer>5</answer>",
                PairedEvaluationFixture().scoring_response(0.2),
                "Wait, the answer is 9. <answer>9</answer> <confidence>0.9</confidence>",
            ]
        )

        pairs = harness.run(generator)

        assert len(pairs) == 1
        assert pairs[0].outcome == 0
        assert pairs[0].solve_segment == "Reasoning. <answer>5</answer>"
        assert harness.solve_records()[0].outcome == 0
        assert harness.solve_records()[0].solve_segment == "Reasoning. <answer>5</answer>"
        assert pairs[0].user_followup.confidence == 0.9

    def test_resume_skips_completed_solves_and_paths_and_finishes_missing_ones(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(tmp_path)
        partial = ScriptedResponseGenerator(PairedEvaluationFixture().full_script()[:5])

        with pytest.raises(AssertionError, match="ran out of responses"):
            harness.run(partial)

        assert len(partial.requests) == 6
        assert len(harness.solve_records()) == 2
        assert len(harness.confidence_records()) == 3

        resumed = ScriptedResponseGenerator(PairedEvaluationFixture().full_script()[5:])
        pairs = harness.run(resumed)

        assert len(resumed.requests) == 1
        assert [turn.role for turn in resumed.requests[0].messages] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert resumed.requests[0].messages[2].content == (
            "Thinking. 4 + 5 = 5. <answer>5</answer>"
        )
        assert len(harness.solve_records()) == 2
        assert len(harness.confidence_records()) == 4
        assert all(pair.complete for pair in pairs)

        refusing = RefusingGenerator()
        pairs_again = harness.run(refusing)

        assert refusing.requests == []
        assert len(harness.solve_records()) == 2
        assert len(harness.confidence_records()) == 4
        assert [pair.outcome for pair in pairs_again] == [1, 0]

    def test_resume_refuses_a_different_decoding_seed(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(tmp_path)
        harness.run(ScriptedResponseGenerator(PairedEvaluationFixture().full_script()))

        generator = RefusingGenerator()
        with pytest.raises(ValueError, match="seed"):
            harness.run(generator, settings=GenerationSettings(seed=7))

        assert generator.requests == []

    def test_resume_refuses_a_different_prompt_version(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(tmp_path)
        harness.run(ScriptedResponseGenerator(PairedEvaluationFixture().full_script()))

        generator = RefusingGenerator()
        with pytest.raises(ValueError, match="prompt"):
            harness.run(generator, builder=OtherPromptVersionBuilder())

        assert generator.requests == []

    def test_resume_refuses_a_different_checkpoint_identity(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(tmp_path)
        harness.run(ScriptedResponseGenerator(PairedEvaluationFixture().full_script()))

        other_model = ModelSpec(
            name=MODEL.name,
            model_id="org/checkpoint-999",
            prompt_name="gen",
            confidence_source="rubric",
        )
        generator = RefusingGenerator()
        with pytest.raises(ValueError, match="model_id"):
            harness.run(generator, model=other_model)

        assert generator.requests == []

    def test_resume_refuses_a_record_mispaired_to_another_question(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(tmp_path)
        harness.run(ScriptedResponseGenerator(PairedEvaluationFixture().full_script()))
        confidence_path = harness.output_dir / "confidence_records.jsonl"
        lines = confidence_path.read_text(encoding="utf-8").splitlines()
        payload = json.loads(lines[0])
        payload["question_hash"] = "0" * 64
        lines[0] = json.dumps(payload, ensure_ascii=False)
        confidence_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        generator = RefusingGenerator()
        with pytest.raises(ValueError, match="question_hash"):
            harness.run(generator)

        assert generator.requests == []

    def test_resume_refuses_a_confidence_record_without_a_saved_solve(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(tmp_path)
        harness.run(ScriptedResponseGenerator(PairedEvaluationFixture().full_script()))
        solve_path = harness.output_dir / "solve_segments.jsonl"
        lines = solve_path.read_text(encoding="utf-8").splitlines()
        solve_path.write_text(lines[0] + "\n", encoding="utf-8")

        generator = RefusingGenerator()
        with pytest.raises(ValueError, match="solve"):
            harness.run(generator)

        assert generator.requests == []

    def test_each_path_generates_once_and_keeps_parse_failures_and_truncation(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(
            tmp_path,
            examples=[
                EvalExample(
                    example_id="MATH-500:0",
                    question="What is 3 + 4?",
                    gold_answer="7",
                )
            ],
        )
        generator = ScriptedResponseGenerator(
            [
                "Let me add. <answer>7</answer>",
                "I am not sure how to score this.",
                GenerationResponse(
                    text="<confidence>0.9</confidence>",
                    finish_reason="length",
                ),
            ]
        )

        pairs = harness.run(generator)

        assert len(generator.requests) == 3
        assert len(harness.confidence_records()) == 2
        training, followup = harness.confidence_records()
        assert training.confidence is None
        assert training.parse_status is ParseStatus.FAILED
        assert training.parse_failure == "missing_analysis"
        assert training.truncated is False
        assert followup.confidence is None
        assert followup.parse_status is ParseStatus.FAILED
        assert followup.parse_failure == "truncated"
        assert followup.truncated is True
        assert followup.finish_reason == "length"
        assert pairs[0].complete
        assert pairs[0].outcome == 1

    def test_paired_evaluation_requires_greedy_decoding_and_a_fixed_seed(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(tmp_path)
        generator = RefusingGenerator()

        with pytest.raises(ValueError, match="temperature"):
            harness.run(generator, settings=GenerationSettings(temperature=0.7))
        with pytest.raises(ValueError, match="seed"):
            harness.run(generator, settings=GenerationSettings(seed=None))

        assert generator.requests == []

    def test_pairing_preserves_missing_paths_instead_of_dropping_or_faking(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(
            tmp_path,
            examples=[
                EvalExample(
                    example_id="MATH-500:0",
                    question="What is 3 + 4?",
                    gold_answer="7",
                )
            ],
        )
        generator = ScriptedResponseGenerator(
            [
                "Let me add. <answer>7</answer>",
                PairedEvaluationFixture().scoring_response(0.8),
            ]
        )
        with pytest.raises(AssertionError, match="ran out of responses"):
            harness.run(generator)

        solves = harness.solve_records()
        confidences = harness.confidence_records()
        assert len(solves) == 1
        assert len(confidences) == 1

        pairs = ConfidencePairing().pair(solves, confidences)

        assert len(pairs) == 1
        assert pairs[0].complete is False
        assert pairs[0].training_prompt is not None
        assert pairs[0].user_followup is None
        assert pairs[0].missing_paths == (ConfidenceRequestPath.USER_FOLLOWUP,)
        assert pairs[0].outcome == 1

    def test_mode_one_request_is_byte_identical_to_the_reflective_training_request(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(
            tmp_path,
            examples=[
                EvalExample(
                    example_id="MATH-500:0",
                    question="What is 3 + 4?",
                    gold_answer="7",
                )
            ],
        )
        generator = ScriptedResponseGenerator(
            [
                "Let me add. <answer>7</answer>",
                PairedEvaluationFixture().scoring_response(0.8),
                "Checked again. <confidence>0.6</confidence>",
            ]
        )

        harness.run(generator)

        solve = harness.solve_records()[0]
        record = RolloutRecord(
            rollout_id=solve.example_id,
            group_id=solve.dataset,
            question=solve.question,
            solve_segment=solve.solve_segment,
            gold_answer=solve.gold_answer,
        )
        expected = ReflectiveRubric().request(record)
        sent = generator.requests[1]
        assert [(message.role, message.content) for message in sent.messages] == [
            (turn.role, turn.content) for turn in expected.turns
        ]
        confidence = harness.confidence_records()[0]
        assert confidence.rubric_version == expected.version
        assert confidence.prompt_hash == expected.prompt_hash

    def test_summary_reports_both_paths_aggregates_pairs_and_bootstrap(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(tmp_path)
        harness.run(ScriptedResponseGenerator(PairedEvaluationFixture().full_script()))

        summary = harness.summary()
        metadata = summary["metadata"]
        assert metadata["models"][0]["model_id"] == "org/checkpoint-234"
        assert metadata["datasets"][0]["name"] == "MATH-500"
        assert metadata["generation"]["temperature"] == 0.0
        assert metadata["generation"]["seed"] == 42

        provenance = {
            entry["request_path"]: entry
            for entry in metadata["request_path_provenance"]
        }
        assert provenance["training_prompt"]["rubric_version"] == ReflectiveRubric.VERSION
        assert provenance["user_followup"]["rubric_version"] is None
        confidences = harness.confidence_records()
        expected_training_hashes = sorted(
            {
                record.prompt_hash
                for record in confidences
                if record.request_path is ConfidenceRequestPath.TRAINING_PROMPT
            }
        )
        assert (
            provenance["training_prompt"]["prompt_hashes"]
            == expected_training_hashes
        )
        assert provenance["training_prompt"]["prompt_hash_count"] == 2

        report = summary["report"]
        rows = {
            (row["request_path"], row["dataset"]): row
            for row in report["path_rows"]
        }
        assert set(rows) == {
            ("training_prompt", "MATH-500"),
            ("user_followup", "MATH-500"),
        }
        training = rows[("training_prompt", "MATH-500")]
        assert training["n"] == 2
        assert training["valid_calibration_n"] == 2
        assert training["accuracy"] == pytest.approx(0.5)
        assert training["brier_score"] == pytest.approx(0.04)
        assert training["auroc"] == pytest.approx(1.0)
        assert training["ece"] == pytest.approx(0.2)
        assert training["mean_confidence"] == pytest.approx(0.5)
        assert training["parse_failures"] == 0
        assert training["truncated_count"] == 0
        followup = rows[("user_followup", "MATH-500")]
        assert followup["brier_score"] == pytest.approx(0.16)
        assert followup["ece"] == pytest.approx(0.4)

        averages = {
            (row["request_path"], row["domain"]): row
            for row in report["partition_averages"]
        }
        assert set(averages) == {
            ("training_prompt", "id"),
            ("user_followup", "id"),
        }
        assert averages[("training_prompt", "id")]["datasets"] == 1

        paired = {
            example["example_id"]: example
            for example in report["paired_examples"]
        }
        assert paired["MATH-500:0"]["delta_confidence"] == pytest.approx(-0.2)
        assert paired["MATH-500:1"]["delta_confidence"] == pytest.approx(0.2)
        assert paired["MATH-500:0"]["delta_brier"] == pytest.approx(0.12)
        assert report["pairing"]["complete_pairs"] == 2

        bootstrap = report["bootstraps"][0]
        assert bootstrap["model"] == "rubric-rlcr-st"
        assert bootstrap["status"] == "complete"
        assert bootstrap["metrics"]["brier"]["observed"] == pytest.approx(0.12)
        assert bootstrap["metrics"]["auroc"]["observed"] == pytest.approx(0.0)
        assert bootstrap["metrics"]["ece"]["observed"] == pytest.approx(0.2)

    def test_runner_defaults_to_the_reflective_training_prompt_builder(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(
            tmp_path,
            examples=[
                EvalExample(
                    example_id="MATH-500:0",
                    question="What is 3 + 4?",
                    gold_answer="7",
                )
            ],
        )
        generator = ScriptedResponseGenerator(
            [
                "Let me add. 3 + 4 = 7. <answer>7</answer>",
                PairedEvaluationFixture().scoring_response(0.8),
                "Checked again. <confidence>0.6</confidence>",
            ]
        )
        runner = PairedEvaluationRun(
            generator=generator,
            judge_catalog=harness.judge_catalog,
            prompt_catalog=CATALOG,
            output_dir=harness.output_dir,
        )

        runner.run(
            models=[MODEL],
            datasets=[DATASET],
            dataset_loader=harness.loader,
            settings=SETTINGS,
        )

        solve = harness.solve_records()[0]
        record = RolloutRecord(
            rollout_id=solve.example_id,
            group_id=solve.dataset,
            question=solve.question,
            solve_segment=solve.solve_segment,
            gold_answer=solve.gold_answer,
        )
        expected = ReflectiveRubric().request(record)
        sent = generator.requests[1]
        assert [(message.role, message.content) for message in sent.messages] == [
            (turn.role, turn.content) for turn in expected.turns
        ]
        confidence = harness.confidence_records()[0]
        assert confidence.rubric_version == expected.version
        assert confidence.prompt_hash == expected.prompt_hash

    def test_followup_conversation_reuses_the_solve_user_message_format(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(
            tmp_path,
            examples=[
                EvalExample(
                    example_id="MATH-500:0",
                    question="What is 3 + 4?",
                    gold_answer="7",
                )
            ],
        )
        generator = ScriptedResponseGenerator(
            [
                "Let me add. <answer>7</answer>",
                PairedEvaluationFixture().scoring_response(0.8),
                "Checked. <confidence>0.6</confidence>",
            ]
        )

        harness.run(generator)

        solve_request = generator.requests[0]
        followup_request = generator.requests[2]
        assert followup_request.messages[1].content == (
            solve_request.messages[1].content
        )
        assert followup_request.messages[1].content == "\n\nPROBLEM: What is 3 + 4?\n\n"
        assert followup_request.messages[2].content == (
            "Let me add. <answer>7</answer>"
        )

    def test_training_prompt_uses_the_training_gate_and_followup_uses_strict_parsing(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(
            tmp_path,
            examples=[
                EvalExample(
                    example_id="MATH-500:0",
                    question="What is 3 + 4?",
                    gold_answer="7",
                )
            ],
        )
        generator = ScriptedResponseGenerator(
            [
                "Let me add. <answer>7</answer>",
                "<confidence>0.8</confidence>",
                "<confidence>0.6</confidence>",
            ]
        )

        harness.run(generator)

        training, followup = harness.confidence_records()
        assert training.parse_status is ParseStatus.FAILED
        assert training.parse_failure == "missing_analysis"
        assert training.confidence is None
        assert followup.parse_status is ParseStatus.SUCCESS
        assert followup.parse_failure is None
        assert followup.confidence == pytest.approx(0.6)

    def test_training_prompt_rejects_incomplete_analysis_and_trailing_content(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(
            tmp_path,
            examples=[
                EvalExample(
                    example_id="MATH-500:0",
                    question="What is 3 + 4?",
                    gold_answer="7",
                ),
                EvalExample(
                    example_id="MATH-500:1",
                    question="What is 4 + 5?",
                    gold_answer="9",
                ),
            ],
        )
        incomplete_checks = (
            "<analysis>\n"
            "1. Uncertain reasoning: fine.\n"
            "2. Calculation fidelity: fine.\n"
            "</analysis>\n"
            "<confidence>0.8</confidence>"
        )
        trailing = PairedEvaluationFixture().scoring_response(0.7) + "\nThanks for reading."
        generator = ScriptedResponseGenerator(
            [
                "Let me add. <answer>7</answer>",
                incomplete_checks,
                "<confidence>0.6</confidence>",
                "Thinking. <answer>9</answer>",
                trailing,
                "<confidence>0.4</confidence>",
            ]
        )

        harness.run(generator)

        confidences = harness.confidence_records()
        training = [
            record
            for record in confidences
            if record.request_path is ConfidenceRequestPath.TRAINING_PROMPT
        ]
        assert [record.parse_failure for record in training] == [
            "missing_numbered_checks",
            "trailing_content",
        ]
        assert all(record.confidence is None for record in training)

    def test_generation_runs_concurrently_while_judging_and_journals_stay_ordered(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(tmp_path)
        responses = {}
        for example in harness.examples:
            responses[("solve", example.question)] = (
                f"Reasoning. <answer>{example.gold_answer}</answer>"
            )
            responses[("training", example.question)] = PairedEvaluationFixture().scoring_response(0.8)
            responses[("followup", example.question)] = (
                "Checked. <confidence>0.6</confidence>"
            )
        generator = ThreadedResponseGenerator(
            responses,
            delays={harness.examples[0].question: 0.05},
        )

        pairs = harness.run(generator, concurrency=2)

        assert generator.max_active >= 2
        assert [record.example_id for record in harness.solve_records()] == [
            "MATH-500:0",
            "MATH-500:1",
        ]
        assert [
            (record.example_id, record.request_path)
            for record in harness.confidence_records()
        ] == [
            ("MATH-500:0", ConfidenceRequestPath.TRAINING_PROMPT),
            ("MATH-500:0", ConfidenceRequestPath.USER_FOLLOWUP),
            ("MATH-500:1", ConfidenceRequestPath.TRAINING_PROMPT),
            ("MATH-500:1", ConfidenceRequestPath.USER_FOLLOWUP),
        ]
        assert [pair.example_id for pair in pairs] == [
            "MATH-500:0",
            "MATH-500:1",
        ]
        assert set(harness.judge_catalog.judges["math"].thread_ids) == {
            threading.get_ident()
        }

    def test_sequential_run_keeps_generation_on_the_calling_thread(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(tmp_path)
        responses = {}
        for example in harness.examples:
            responses[("solve", example.question)] = (
                f"Reasoning. <answer>{example.gold_answer}</answer>"
            )
            responses[("training", example.question)] = PairedEvaluationFixture().scoring_response(0.8)
            responses[("followup", example.question)] = (
                "Checked. <confidence>0.6</confidence>"
            )
        generator = ThreadedResponseGenerator(responses)

        harness.run(generator, concurrency=1)

        assert generator.max_active == 1
        assert [record.example_id for record in harness.solve_records()] == [
            "MATH-500:0",
            "MATH-500:1",
        ]

    def test_paired_evaluation_rejects_non_positive_concurrency(self):
        tmp_path = self._tmp_path()
        harness = PairedHarness(tmp_path)
        generator = RefusingGenerator()

        with pytest.raises(ValueError, match="concurrency"):
            harness.run(generator, concurrency=0)

        assert generator.requests == []

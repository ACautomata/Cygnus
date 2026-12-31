import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import asyncio
import json

import pytest

from cygnus.adapters.health import (
    HealthAgentLoopManager,
    HealthCheckHook,
    HealthCheckRunner,
    HealthConfig,
    HealthConfigReader,
    HealthMetricsWriter,
    HealthObservation,
    HealthReportBuilder,
    HealthSchedule,
    HealthSliceBuilder,
    HealthSliceEntry,
    HealthSliceLoader,
    HealthSliceWriter,
    TensorDictStepReader,
)
from cygnus.adapters.health_audit import (
    HealthAuditReader,
    HealthAuditWriter,
)
from cygnus.adapters.scoring_segment import (
    ScoringSegmentConfig,
    ScoringSegmentRunner,
    TextGeneration,
)
from cygnus.reward.model import ParseStatus
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.cli.build_health_slice import HealthSliceBuildCommand

from cygnus.adapters.health_audit import HealthAuditFactory
from cygnus.adapters import health_audit
from cygnus.adapters import health


class ObservationTable:
    """Builds health observations with explicit diagnostic fields."""

    def make(
        self,
        group_id="g1",
        rollout_id="r1",
        outcome=1,
        confidence=0.5,
        parse_status=ParseStatus.SUCCESS,
        reward=1.4,
        format=1,
        brier_term=0.75,
        answer_length_tokens=100,
    ):
        return HealthObservation(
            group_id=group_id,
            rollout_id=rollout_id,
            format=format,
            outcome=outcome,
            confidence=confidence,
            parse_status=parse_status,
            brier_term=brier_term,
            reward=reward,
            answer_length_tokens=answer_length_tokens,
        )


class TestHealth(unittest.TestCase):

    def test_report_matches_worked_example_with_auroc_ties_and_ece_bins(self):
        table = ObservationTable()
        observations = [
            table.make("g1", "r1", 1, 0.5, reward=1.4, answer_length_tokens=100),
            table.make("g1", "r2", 0, 0.5, reward=1.0, answer_length_tokens=120),
            table.make("g2", "r3", 1, 0.9, reward=1.45, answer_length_tokens=80),
            table.make("g2", "r4", 0, 0.1, reward=0.55, answer_length_tokens=90),
        ]

        report = HealthReportBuilder().build(observations, group_count=2)

        assert report.n == 4
        assert report.groups == 2
        assert report.auroc == pytest.approx(0.875)
        assert report.brier_score == pytest.approx(0.13)
        assert report.ece == pytest.approx(0.05)
        assert report.accuracy == pytest.approx(0.5)
        assert report.correct_confidence_mean == pytest.approx(0.7)
        assert report.incorrect_confidence_mean == pytest.approx(0.3)
        assert report.correct_count == 2
        assert report.incorrect_count == 2
        assert report.correct_minus_incorrect_reward_gap_mean == pytest.approx(0.65)
        assert report.mixed_group_count == 2
        assert report.zero_reward_variance_group_count == 0
        assert report.zero_reward_variance_group_fraction == pytest.approx(0.0)
        assert report.empty_group_count == 0
        assert report.answer_length_tokens_mean == pytest.approx(97.5)
        assert report.format_mean == pytest.approx(1.0)
        assert report.outcome_mean == pytest.approx(0.5)
        assert report.brier_term_mean == pytest.approx(0.75)
        assert report.reward_mean == pytest.approx(1.1)

    def test_report_puts_one_and_zero_on_the_ece_outer_edges(self):
        table = ObservationTable()
        observations = [
            table.make("g1", "r1", outcome=1, confidence=0.0),
            table.make("g1", "r2", outcome=0, confidence=1.0),
        ]

        report = HealthReportBuilder().build(observations, group_count=1)

        assert report.ece == pytest.approx(1.0)
        assert report.brier_score == pytest.approx(1.0)

    def test_report_handles_empty_input_and_empty_groups(self):
        report = HealthReportBuilder().build([], group_count=500)

        assert report.n == 0
        assert report.groups == 0
        assert report.empty_group_count == 500
        assert report.auroc is None
        assert report.brier_score is None
        assert report.ece is None
        assert report.correct_confidence_mean is None
        assert report.incorrect_confidence_mean is None
        assert report.correct_minus_incorrect_reward_gap_mean is None
        assert report.mixed_group_count == 0
        assert report.zero_reward_variance_group_fraction is None
        assert report.answer_length_tokens_mean is None
        assert report.reward_mean is None

    def test_report_handles_all_wrong_and_all_right_groups(self):
        table = ObservationTable()
        all_wrong = [
            table.make("g1", "r1", 0, 0.4, reward=0.9),
            table.make("g1", "r2", 0, 0.6, reward=0.95),
        ]
        all_right = [
            table.make("g2", "r3", 1, 0.8, reward=1.4),
            table.make("g2", "r4", 1, 0.9, reward=1.5),
        ]

        wrong_report = HealthReportBuilder().build(all_wrong, group_count=1)
        right_report = HealthReportBuilder().build(all_right, group_count=1)

        assert wrong_report.correct_confidence_mean is None
        assert wrong_report.incorrect_confidence_mean == pytest.approx(0.5)
        assert wrong_report.correct_minus_incorrect_reward_gap_mean is None
        assert wrong_report.mixed_group_count == 0
        assert right_report.correct_confidence_mean == pytest.approx(0.85)
        assert right_report.incorrect_confidence_mean is None
        assert right_report.correct_minus_incorrect_reward_gap_mean is None

    def test_report_counts_zero_variance_groups_and_parse_failure_rates(self):
        table = ObservationTable()
        observations = [
            table.make("g1", "r1", 1, 0.5, parse_status=ParseStatus.SUCCESS, reward=1.0),
            table.make(
                "g1",
                "r2",
                0,
                0.5,
                parse_status=ParseStatus.REASKED_SUCCESS,
                reward=1.0,
            ),
            table.make("g2", "r3", 0, 0.25, parse_status=ParseStatus.IMPUTED, reward=0.9),
            table.make("g2", "r4", 0, 0.75, parse_status=ParseStatus.SUCCESS, reward=1.1),
        ]

        report = HealthReportBuilder().build(observations, group_count=3)

        assert report.zero_reward_variance_group_count == 1
        assert report.zero_reward_variance_group_fraction == pytest.approx(0.5)
        assert report.empty_group_count == 1
        assert report.parse_failure_rate_before == pytest.approx(0.5)
        assert report.parse_failure_rate_after == pytest.approx(0.25)

    def test_schedule_runs_step_zero_and_every_interval_once(self):
        schedule = HealthSchedule(interval=10)

        assert schedule.health_step(1) == 0
        assert schedule.health_step(1) is None
        assert schedule.health_step(2) is None
        assert schedule.health_step(11) == 10
        assert schedule.health_step(12) is None
        assert schedule.health_step(21) == 20


class SliceRows:
    """Parquet-shaped rows used by the slice builder tests."""

    def make(self, index, question=None, answer=None):
        return {
            "data_source": "cygnus/big-math-digits",
            "prompt": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": f"\n\nPROBLEM: {question}\n\n"},
            ],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": answer},
            "extra_info": {
                "split": "test",
                "index": index,
                "question": question,
                "answer": answer,
            },
        }


class TestHealth2(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_slice_builder_takes_the_first_n_rows_in_source_order(self):
        rows = SliceRows()
        source = [
            rows.make(7, "seven", "7"),
            rows.make(3, "three", "3"),
            rows.make(9, "nine", "9"),
        ]

        entries = HealthSliceBuilder().build(source, size=2)

        assert [entry.slice_index for entry in entries] == [0, 1]
        assert [entry.source_index for entry in entries] == [7, 3]
        assert [entry.question for entry in entries] == ["seven", "three"]
        assert [entry.gold_answer for entry in entries] == ["7", "3"]
        assert entries[0].prompt[1]["content"] == "\n\nPROBLEM: seven\n\n"

    def test_slice_loader_reads_jsonl_in_order_and_rejects_short_slices(self):
        tmp_path = self._tmp_path
        path = tmp_path / "slice.jsonl"
        entries = [
            HealthSliceEntry(
                slice_index=0,
                source_index=5,
                question="five",
                gold_answer="5",
                prompt=(
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "u"},
                ),
            ),
            HealthSliceEntry(
                slice_index=1,
                source_index=6,
                question="six",
                gold_answer="6",
                prompt=(
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "u"},
                ),
            ),
        ]
        HealthSliceWriter().write(entries, path)

        loaded = HealthSliceLoader().load(path, size=2)

        assert [entry.question for entry in loaded] == ["five", "six"]
        assert loaded[1].source_index == 6
        with pytest.raises(ValueError):
            HealthSliceLoader().load(path, size=3)

    def test_health_config_reader_defaults_to_the_enabled_500_question_check(self):
        config = HealthConfigReader().read(
            {
                "CYGNUS_HEALTH_SLICE_PATH": "/data/slice.jsonl",
                "CYGNUS_HEALTH_OUTPUT_DIR": "/runs/r1",
            }
        )

        assert config.enabled is True
        assert config.slice_path == "/data/slice.jsonl"
        assert config.output_dir == "/runs/r1"
        assert config.interval == 10
        assert config.slice_size == 500
        assert config.rollouts_per_question == 4
        assert config.concurrency == 64
        assert config.scoring_max_tokens == 2048
        assert config.reask_max_tokens == 20

    def test_health_config_reader_preserves_launch_attempt_id(self):
        config = HealthConfigReader().read({"CYGNUS_HEALTH_ATTEMPT_ID": "launch-42"})
        assert config.attempt_id == "launch-42"

    def test_health_config_reader_can_disable_the_check(self):
        config = HealthConfigReader().read({"CYGNUS_HEALTH_ENABLED": "0"})

        assert config.enabled is False

    def test_metrics_writer_writes_step_keyed_lines_and_a_json_summary(self):
        tmp_path = self._tmp_path
        writer = HealthMetricsWriter(
            output_dir=tmp_path,
            config=HealthConfig(
                enabled=True,
                slice_path="/data/slice.jsonl",
                output_dir=str(tmp_path),
                interval=10,
                slice_size=2,
                rollouts_per_question=4,
            ),
            slice_signature="abc123",
        )
        table = ObservationTable()
        report = HealthReportBuilder().build([table.make("g1", "r1")], group_count=1)

        writer.write(step=0, report=report, timing={"duration_s": 12.0})
        writer.write(step=10, report=report, timing={"duration_s": 13.0})

        lines = [
            json.loads(line)
            for line in (tmp_path / "health_metrics.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert [line["step"] for line in lines] == [0, 10]
        assert lines[0]["data"]["health/n"] == 1
        assert lines[0]["data"]["health/duration_s"] == 12.0

        summary = json.loads((tmp_path / "health_summary.json").read_text(encoding="utf-8"))
        assert summary["slice"]["signature"] == "abc123"
        assert summary["schedule"]["interval"] == 10
        assert [check["step"] for check in summary["checks"]] == [0, 10]


class BudgetFakeTokenizer:
    """Minimal chat tokenizer routing solve, scoring, and re-ask prompts."""

    def apply_chat_template(
        self, messages, add_generation_prompt=True, tokenize=True, **kwargs
    ):
        if messages[-1]["content"] == ConfidenceParser.REASK_PROMPT:
            return [3]
        if len(messages) >= 3:
            return [2]
        return [1]

    def decode(self, token_ids, skip_special_tokens=True):
        texts = {
            10: "<think>3 + 4</think><answer>2</answer>",
            20: "<analysis>ok</analysis><confidence>0.8</confidence>",
        }
        return texts[int(token_ids[0])]


class BudgetLlmClient:
    """Rollout-server double recording sampling params per request."""

    def __init__(self):
        self.requests = []

    async def generate(self, request_id, prompt_ids, sampling_params):
        self.requests.append((list(prompt_ids), dict(sampling_params)))
        await asyncio.sleep(0)
        token = 10 if prompt_ids[0] == 1 else 20
        return SimpleNamespace(
            token_ids=(token,),
            stop_reason="stop",
            log_probs=None,
            extra_fields={},
        )


class TestHealthScoringBudget(unittest.TestCase):
    def _run_factory(self, environ):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        tmp_path = Path(tmp_dir.name)
        slice_path = tmp_path / "slice.jsonl"
        HealthSliceWriter().write(
            [
                HealthSliceEntry(
                    slice_index=0,
                    source_index=0,
                    question="q0",
                    gold_answer="2",
                    prompt=(
                        {"role": "system", "content": "s"},
                        {"role": "user", "content": "u"},
                    ),
                )
            ],
            slice_path,
        )
        base_env = {
            "CYGNUS_HEALTH_SLICE_PATH": str(slice_path),
            "CYGNUS_HEALTH_OUTPUT_DIR": str(tmp_path / "out"),
            "CYGNUS_HEALTH_SLICE_SIZE": "1",
            "CYGNUS_HEALTH_ROLLOUTS_PER_QUESTION": "1",
            "CYGNUS_HEALTH_ATTEMPT_ID": "budget-test",
        }
        config = HealthConfigReader().read({**base_env, **environ})
        tokenizer = BudgetFakeTokenizer()
        client = BudgetLlmClient()
        factory = health.HealthCheckFactory()
        with patch.object(
            health.HealthCheckFactory, "_tokenizer", return_value=tokenizer
        ):
            hook = factory.create(config, SimpleNamespace(), client)
        hook.run(step=0)
        summary = json.loads(
            (Path(config.output_dir) / "health_summary.json").read_text(
                encoding="utf-8"
            )
        )
        return config, summary, client.requests

    def test_default_2048_budget_reaches_scoring_requests_and_summary(self):
        config, summary, requests = self._run_factory({})

        assert config.scoring_max_tokens == 2048
        assert summary["decoding"]["scoring_max_tokens"] == 2048
        scoring = [params for ids, params in requests if ids == [2]]
        assert len(scoring) == 1
        assert all(params["max_tokens"] == 2048 for params in scoring)
        assert all(
            params["max_tokens"] == config.solve_max_tokens
            for ids, params in requests
            if ids == [1]
        )

    def test_explicit_512_budget_reaches_scoring_requests_and_summary(self):
        config, summary, requests = self._run_factory(
            {"CYGNUS_HEALTH_SCORING_MAX_TOKENS": "512"}
        )

        assert config.scoring_max_tokens == 512
        assert summary["decoding"]["scoring_max_tokens"] == 512
        scoring = [params for ids, params in requests if ids == [2]]
        assert len(scoring) == 1
        assert all(params["max_tokens"] == 512 for params in scoring)

    def test_explicit_custom_budget_and_non_positive_rejection(self):
        config, summary, requests = self._run_factory(
            {"CYGNUS_HEALTH_SCORING_MAX_TOKENS": "1024"}
        )
        assert config.scoring_max_tokens == 1024
        assert summary["decoding"]["scoring_max_tokens"] == 1024
        assert all(
            params["max_tokens"] == 1024
            for ids, params in requests
            if ids == [2]
        )

        assert (
            HealthConfig(enabled=True, slice_path="s", output_dir="o").scoring_max_tokens
            == 2048
        )
        for bad in ("0", "-5"):
            with pytest.raises(ValueError, match="CYGNUS_HEALTH_SCORING_MAX_TOKENS"):
                HealthConfigReader().read(
                    {"CYGNUS_HEALTH_SCORING_MAX_TOKENS": bad}
                )


class FakeHealthTemplate:
    """Token ids that identify solve, scoring, and re-ask conversations."""

    def tokenize(self, messages):
        if (
            messages[-1]["role"] == "user"
            and messages[-1]["content"] == ConfidenceParser.REASK_PROMPT
        ):
            return [3, self._seed(messages)]
        if len(messages) >= 3:
            return [2, self._seed(messages)]
        return [1]

    def decode(self, token_ids):
        values = tuple(int(token) for token in token_ids)
        seed = values[1] if len(values) > 1 else -1
        if values[0] == 10:
            return f"<think>seed {seed}</think><answer>2</answer>"
        if values[0] == 11:
            return f"<think>seed {seed}</think><answer>3</answer>"
        return ""

    def _seed(self, messages):
        for message in messages:
            content = message.get("content", "")
            if message.get("role") == "assistant" and "seed " in content:
                suffix = content.split("seed ", 1)[1]
                digits = ""
                for character in suffix:
                    if not character.isdigit():
                        break
                    digits += character
                if digits:
                    return int(digits)
        return -1


class FakeHealthGenerator:
    """Deterministic solve and scoring texts keyed by the per-rollout seed."""

    def __init__(self):
        self.requests = []

    async def generate(self, prompt_ids, sampling_params):
        self.requests.append((list(prompt_ids), dict(sampling_params)))
        await asyncio.sleep(0)
        prompt = [int(token) for token in prompt_ids]
        if prompt[0] == 1:
            seed = int(sampling_params.get("seed", 0))
            token = 10 if seed in {43, 44} else 11
            return TextGeneration(
                text="",
                token_ids=(token, seed),
                stop_reason="length" if seed == 45 else "stop",
                weight_step=10,
            )
        if prompt[0] == 2:
            seed = prompt[1]
            texts = {
                43: "<confidence>0.8</confidence>",
                44: "bad",
                45: "<confidence>0.4</confidence>",
                46: "bad",
                47: "<confidence>not-a-number</confidence>",
            }
            return TextGeneration(
                text=texts[seed],
                token_ids=(20,),
                stop_reason="length" if seed == 45 else "stop",
                weight_step=11,
            )
        if prompt[0] == 3:
            seed = prompt[1]
            text = {44: "60", 47: "80"}.get(seed, "bad")
            return TextGeneration(
                text=text,
                token_ids=(21,),
                stop_reason="stop",
                weight_step=12,
            )
        raise AssertionError(f"unexpected prompt ids {prompt}")


class HealthRunnerHarness:
    """Builds the fixed two-question slice and the runner around fakes."""

    def entries(self):
        return [
            HealthSliceEntry(
                slice_index=0,
                source_index=0,
                question="q0",
                gold_answer="2",
                prompt=(
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "\n\nPROBLEM: q0\n\n"},
                ),
            ),
            HealthSliceEntry(
                slice_index=1,
                source_index=1,
                question="q1",
                gold_answer="4",
                prompt=(
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "\n\nPROBLEM: q1\n\n"},
                ),
            ),
        ]

    def config(self):
        return HealthConfig(
            enabled=True,
            slice_path="/data/slice.jsonl",
            output_dir="/runs/r1",
            interval=10,
            slice_size=2,
            rollouts_per_question=2,
            concurrency=4,
            solve_max_tokens=32,
            seed=43,
            run_name="fixture-run",
            source_revision="fixture-revision",
        )

    def runner(self, audit_writer=None, generator=None, audit_factory=None):
        template = FakeHealthTemplate()
        generator = generator or FakeHealthGenerator()
        scoring_runner = ScoringSegmentRunner(
            template=template,
            generator=generator,
            parser=ConfidenceParser(),
            rubric=Rubric(),
            config=ScoringSegmentConfig(max_tokens=16, reask_max_tokens=8),
        )
        return HealthCheckRunner(
            config=self.config(),
            entries=self.entries(),
            template=template,
            generator=generator,
            scoring_runner=scoring_runner,
            audit_writer=audit_writer,
            audit_factory=audit_factory,
        )

    def error_runner(self, stage, audit_writer=None):
        template = FakeHealthTemplate()
        generator = FailingHealthGenerator(stage)
        scoring_runner = ScoringSegmentRunner(
            template=template,
            generator=generator,
            parser=ConfidenceParser(),
            rubric=Rubric(),
            config=ScoringSegmentConfig(max_tokens=16, reask_max_tokens=8),
        )
        return HealthCheckRunner(
            config=self.config(),
            entries=self.entries()[:1],
            template=template,
            generator=generator,
            scoring_runner=scoring_runner,
            audit_writer=audit_writer,
        )


class OneSolveFailure:
    def __init__(self):
        self.generator = FakeHealthGenerator()

    async def generate(self, prompt_ids, sampling_params):
        if prompt_ids[0] == 1 and sampling_params.get("seed") == 46:
            raise TimeoutError("fixture one solve failure")
        return await self.generator.generate(prompt_ids, sampling_params)


class InterruptedGenerator:
    def __init__(self):
        self.generator = FakeHealthGenerator()

    async def generate(self, prompt_ids, sampling_params):
        if prompt_ids[0] == 1 and sampling_params.get("seed") == 44:
            await asyncio.sleep(0.05)
            raise KeyboardInterrupt("stop after first completed rollout")
        return await self.generator.generate(prompt_ids, sampling_params)


class FailingAuditSink:
    def append(self, step, audit):
        raise OSError("audit disk full")


class OneShotFailure:
    def __init__(self):
        self.calls = 0

    def append(self, step, audit):
        self.calls += 1
        raise OSError("one group flush failed")


class TransientFailure:
    def __init__(self, tmp_path):
        self.writer = HealthAuditWriter(tmp_path)
        self.calls = 0

    def append(self, step, audit):
        self.calls += 1
        if self.calls == 1:
            raise OSError("temporary full disk")
        self.writer.append(step, audit)


class BrokenFactory:
    def build(self, step, entry, index, result, *args):
        if entry.slice_index == 0 and index == 0:
            raise RuntimeError("cannot build audit")
        return HealthAuditFactory().build(step, entry, index, result, *args)


class BrokenScorer:
    def score_batch(self, records):
        raise RuntimeError("reward scoring unavailable")


class BrokenEntry:
    def create(self, *args):
        return BrokenScorer()


class TestHealth3(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_runner_reuses_the_reward_entry_and_imputes_within_a_group(self):
        check = HealthRunnerHarness().runner().run(step=0)
        record = asyncio.run(check)

        assert record.rollouts[0].question_hash
        report = record.report

        assert record.step == 0
        assert report.n == 4
        assert report.groups == 2
        assert report.accuracy == pytest.approx(0.5)
        assert report.auroc == pytest.approx(1.0)
        assert report.brier_score == pytest.approx(0.13)
        assert report.ece == pytest.approx(0.35)
        assert report.correct_confidence_mean == pytest.approx(0.7)
        assert report.incorrect_confidence_mean == pytest.approx(0.4)
        assert report.parse_failure_rate_before == pytest.approx(0.5)
        assert report.parse_failure_rate_after == pytest.approx(0.25)
        assert report.format_mean == pytest.approx(1.0)
        assert report.brier_term_mean == pytest.approx(0.87)
        assert report.reward_mean == pytest.approx(1.185)
        assert report.answer_length_tokens_mean == pytest.approx(2.0)
        assert report.zero_reward_variance_group_count == 1
        assert report.zero_reward_variance_group_fraction == pytest.approx(0.5)
        assert report.mixed_group_count == 0
        assert record.timing["error_count"] == 0.0
        assert record.timing["duration_s"] >= 0.0

    def test_runner_appends_payloads_needed_to_recompute_each_rollout(self):
        tmp_path = self._tmp_path
        writer = HealthAuditWriter(tmp_path)
        record = asyncio.run(HealthRunnerHarness().runner(audit_writer=writer).run(step=10))
        loaded = HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=10)
        reader = HealthAuditReader(tmp_path / "health_rollouts.jsonl")

        assert [row.rollout_id for row in loaded] == [
            row.rollout_id for row in record.rollouts
        ]
        assert reader.read_text(loaded[0].solve_text_ref) == (
            "<think>seed 43</think><answer>2</answer>"
        )
        assert reader.read_text(loaded[0].gold_answer_ref) == "2"
        assert reader.read_text(loaded[1].scoring_text_ref) == "bad"
        assert reader.read_text(loaded[1].reask_text_ref) == "60"
        assert loaded[0].candidate_answer == "2"
        assert loaded[0].format_valid is True
        assert loaded[0].outcome_train == 1
        assert loaded[1].confidence_initial is None
        assert loaded[1].confidence_scored == pytest.approx(0.6)
        assert loaded[1].confidence_final == pytest.approx(0.6)
        assert loaded[1].parse_status == "reasked_success"
        assert loaded[3].confidence_scored is None
        assert loaded[3].confidence_final == pytest.approx(0.4)
        assert loaded[3].parse_status == "imputed"
        assert loaded[0].run_name == "fixture-run"
        assert loaded[0].source_revision == "fixture-revision"
        assert loaded[0].health_step == 10
        assert loaded[0].source_index == 0
        assert len(loaded[0].gold_answer_hash) == 64
        assert loaded[0].answer_reask_used is False
        assert loaded[0].rollout_index == 0
        assert loaded[0].solve_token_count == 2
        assert loaded[0].solve_finish_reason == "stop"
        assert loaded[0].solve_weight_step == 10
        assert loaded[0].scoring_token_count == 1
        assert loaded[0].scoring_weight_step == 11
        assert loaded[1].reask_used is True
        assert loaded[1].reask_token_count == 1
        assert loaded[1].reask_weight_step == 12
        assert loaded[2].solve_finish_reason == "length"
        assert loaded[2].scoring_finish_reason == "length"
        assert loaded[3].reask_used is True
        assert loaded[3].reask_finish_reason == "stop"
        restored = reader.rollout_record(loaded[0])
        assert restored.question == "q0"
        assert restored.gold_answer == "2"
        assert restored.solve_segment.endswith("<answer>2</answer>")


class FailingHealthGenerator:
    def __init__(self, stage):
        self.generator = FakeHealthGenerator()
        self.stage = stage

    async def generate(self, prompt_ids, sampling_params):
        if self.stage == "solve" and prompt_ids[0] == 1:
            raise TimeoutError("fixture solve failed")
        if self.stage == "scoring" and prompt_ids[0] == 2:
            raise ConnectionError("fixture scoring failed")
        return await self.generator.generate(prompt_ids, sampling_params)


class TestHealth4(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_failed_rollouts_keep_identity_payloads_and_explicit_errors(self):
        for stage, error_type, error_stage in [
            ("solve", "TimeoutError", "solve_generation"),
            ("scoring", "ConnectionError", "scoring"),
        ]:
            with self.subTest(stage=stage, error_type=error_type, error_stage=error_stage):
                with tempfile.TemporaryDirectory() as sub_dir:
                    tmp_path = Path(sub_dir)
                    writer = HealthAuditWriter(tmp_path)
                    check = asyncio.run(HealthRunnerHarness().error_runner(stage, writer).run(step=0))
                    rows = HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=0)
                    reader = HealthAuditReader(tmp_path / "health_rollouts.jsonl")

                    assert check.timing["error_count"] == 2.0
                    assert len(rows) == 2
                    assert [row.generation_status for row in rows] == ["failed"] * 2
                    assert [row.error_type for row in rows] == [error_type] * 2
                    assert [row.error_stage for row in rows] == [error_stage] * 2
                    assert rows[0].question_hash
                    assert rows[0].source_index == 0
                    assert reader.read_text(rows[0].gold_answer_ref) == "2"
                    assert reader.rollout_record(rows[0]).solve_segment == (
                        "" if stage == "solve" else "<think>seed 43</think><answer>2</answer>"
                    )
                    assert rows[0].scoring_parse_status == "missing"
                    assert rows[0].confidence_initial is None
                    assert rows[0].confidence_final is not None
                    assert rows[0].error_message

    def test_format_invalid_rollout_keeps_judgeable_answer_separate_from_train_outcome(self):
        tmp_path = self._tmp_path
        writer = HealthAuditWriter(tmp_path)
        harness = HealthRunnerHarness()
        entries = harness.entries()[:1]
        entries[0] = HealthSliceEntry(
            slice_index=entries[0].slice_index,
            source_index=entries[0].source_index,
            question=entries[0].question,
            gold_answer=entries[0].gold_answer,
            prompt=entries[0].prompt,
        )
        template = FakeHealthTemplate()
        generator = FakeHealthGenerator()
        original_decode = template.decode

        def decode(token_ids):
            if int(token_ids[0]) in {10, 11}:
                return (
                    "seed 43<answer>2</answer>"
                    if int(token_ids[1]) == 43
                    else "<think>seed 44</think><answer>3</answer>"
                )
            return original_decode(token_ids)

        template.decode = decode
        runner = HealthCheckRunner(
            config=harness.config(),
            entries=entries,
            template=template,
            generator=generator,
            scoring_runner=ScoringSegmentRunner(
                template=template,
                generator=generator,
                parser=ConfidenceParser(),
                rubric=Rubric(),
                config=ScoringSegmentConfig(max_tokens=16, reask_max_tokens=8),
            ),
            audit_writer=writer,
        )

        asyncio.run(runner.run(step=0))
        rows = HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=0)

        assert rows[0].candidate_answer == "2"
        assert rows[0].format_valid is False
        assert rows[0].outcome_train == 0
        assert rows[0].reward == 0.0
        assert rows[0].generation_status == "completed"

    def test_one_failed_rollout_does_not_hide_other_records_or_change_sampling(self):
        tmp_path = self._tmp_path
        harness = HealthRunnerHarness()
        template = FakeHealthTemplate()
        generator = OneSolveFailure()
        runner = HealthCheckRunner(
            config=harness.config(),
            entries=harness.entries(),
            template=template,
            generator=generator,
            scoring_runner=ScoringSegmentRunner(
                template=template,
                generator=generator,
                parser=ConfidenceParser(),
                rubric=Rubric(),
                config=ScoringSegmentConfig(max_tokens=16, reask_max_tokens=8),
            ),
            audit_writer=HealthAuditWriter(tmp_path),
        )

        check = asyncio.run(runner.run(step=10))
        rows = HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=10)

        assert check.report.n == 4
        assert check.timing["error_count"] == 1.0
        assert [row.rollout_index for row in rows] == [0, 1, 0, 1]
        assert [row.generation_status for row in rows] == [
            "completed",
            "completed",
            "completed",
            "failed",
        ]
        assert rows[3].error_type == "TimeoutError"
        assert rows[3].error_stage == "solve_generation"
        assert rows[3].candidate_answer is None
        assert rows[3].scoring_parse_status == "missing"
        assert rows[3].confidence_final == pytest.approx(0.4)
        assert rows[3].parse_status == "imputed"
        assert rows[1].reask_used is True
        assert rows[2].solve_finish_reason == "length"
        assert rows[2].scoring_finish_reason == "length"

    def test_completed_rollout_is_appended_before_a_later_rollout_fails(self):
        tmp_path = self._tmp_path
        harness = HealthRunnerHarness()
        template = FakeHealthTemplate()
        generator = InterruptedGenerator()
        runner = HealthCheckRunner(
            config=harness.config(),
            entries=harness.entries()[:1],
            template=template,
            generator=generator,
            scoring_runner=ScoringSegmentRunner(
                template=template,
                generator=generator,
                parser=ConfidenceParser(),
                rubric=Rubric(),
                config=ScoringSegmentConfig(max_tokens=16, reask_max_tokens=8),
            ),
            audit_writer=HealthAuditWriter(tmp_path),
        )

        with pytest.raises(KeyboardInterrupt):
            asyncio.run(runner.run(step=0))
        rows = HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=0)

        assert [row.rollout_index for row in rows] == [0]
        assert rows[0].generation_status == "completed"
        assert rows[0].scoring_parse_status == "success"

    def test_audit_write_failure_preserves_aggregates_and_is_explicit(self):
        tmp_path = self._tmp_path
        check = asyncio.run(
            HealthRunnerHarness().runner(audit_writer=FailingAuditSink()).run(step=0)
        )

        assert check.report.as_metrics()["health/n"] == 4
        assert len(check.audit_errors) == 4
        assert all("audit disk full" in item["error"] for item in check.audit_errors)

    def test_group_flush_failure_reports_every_lost_rollout(self):
        tmp_path = self._tmp_path
        sink = OneShotFailure()
        check = asyncio.run(
            HealthRunnerHarness().runner(audit_writer=sink).run(step=0)
        )
        assert check.report.as_metrics()["health/n"] == 4
        assert len(check.audit_errors) == 4
        assert {item["rollout_id"] for item in check.audit_errors} == {
            f"health-{slice_index}:{rollout_index}"
            for slice_index in (0, 1)
            for rollout_index in (0, 1)
        }
        assert sink.calls == 10

    def test_transient_group_flush_failure_is_retried_and_reconcilable(self):
        tmp_path = self._tmp_path
        sink = TransientFailure(tmp_path)
        check = asyncio.run(HealthRunnerHarness().runner(audit_writer=sink).run(step=10))
        assert check.report.as_metrics()["health/n"] == 4
        assert len(HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=10)) == 4
        assert sink.calls == 5

    def test_non_sink_build_error_survives_flush_error_merging(self):
        tmp_path = self._tmp_path
        check = asyncio.run(
            HealthRunnerHarness()
            .runner(audit_writer=HealthAuditWriter(tmp_path), audit_factory=BrokenFactory())
            .run(step=10)
        )

        assert check.report.as_metrics()["health/n"] == 4
        assert len(check.audit_errors) == 1
        assert check.audit_errors[0]["rollout_id"] == "health-0:0"
        assert "cannot build audit" in check.audit_errors[0]["error"]
        assert len(HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=10)) == 3

    def test_scoring_error_does_not_abort_audit_flush(self):
        tmp_path = self._tmp_path
        original = health_audit.RewardEntryFactory
        health_audit.RewardEntryFactory = BrokenEntry
        try:
            check = asyncio.run(
                HealthRunnerHarness().runner(audit_writer=HealthAuditWriter(tmp_path)).run(step=10)
            )
        finally:
            health_audit.RewardEntryFactory = original

        assert check.report.as_metrics()["health/n"] == 4
        assert check.audit_errors == ()
        assert len(check.rollouts) == 4
        assert len(HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=10)) == 4

    def test_audit_recording_preserves_original_sampling_and_aggregate_metrics(self):
        tmp_path = self._tmp_path
        baseline_generator = FakeHealthGenerator()
        recorded_generator = FakeHealthGenerator()
        baseline = asyncio.run(
            HealthRunnerHarness().runner(generator=baseline_generator).run(step=10)
        )
        recorded = asyncio.run(
            HealthRunnerHarness()
            .runner(
                audit_writer=HealthAuditWriter(tmp_path),
                generator=recorded_generator,
            )
            .run(step=10)
        )

        assert recorded.report.as_metrics() == baseline.report.as_metrics()
        assert recorded.timing["error_count"] == baseline.timing["error_count"]
        assert [row.rollout_id for row in recorded.rollouts] == [
            row.rollout_id for row in baseline.rollouts
        ]
        assert recorded_generator.requests == baseline_generator.requests


class FakeBatch:
    """Step metadata batch that records whether it was changed."""

    def __init__(self, values):
        self.values = dict(values)

    def __getitem__(self, key):
        return self.values[key]

    def __contains__(self, key):
        return key in self.values

    def get(self, key, default=None):
        return self.values.get(key, default)


class NonTensor:
    """Minimal NonTensorData double."""

    def __init__(self, data):
        self.data = data


class FakeInnerManager:
    def __init__(self):
        self.batches = []

    def generate_sequences(self, prompts):
        self.batches.append(prompts)


class FakeHook:
    def __init__(self, fail=False):
        self.fail = fail
        self.steps = []
        self.errors = []

    def run(self, step):
        if self.fail:
            raise RuntimeError("boom")
        self.steps.append(step)

    def record_error(self, step, error):
        self.errors.append((step, str(error)))


class FakeLogger:
    def __init__(self):
        self.messages = []

    def exception(self, message, *args, **kwargs):
        self.messages.append(message % args if args else message)


class TestHealth5(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        self._monkeypatch = monkeypatch

    def test_step_reader_unwraps_non_tensor_step_and_validate(self):
        batch = FakeBatch({"global_steps": NonTensor(11), "validate": NonTensor(False)})

        assert TensorDictStepReader().read(batch) == (11, False)

    def test_manager_runs_health_at_step_zero_and_every_interval(self):
        inner = FakeInnerManager()
        hook = FakeHook()
        manager = HealthAgentLoopManager(
            inner=inner,
            hook=hook,
            schedule=HealthSchedule(interval=10),
            step_reader=TensorDictStepReader(),
            logger=FakeLogger(),
        )
        batches = [
            FakeBatch({"global_steps": 1}),
            FakeBatch({"global_steps": 2}),
            FakeBatch({"global_steps": 11}),
        ]

        for batch in batches:
            manager.generate_sequences(batch)

        assert hook.steps == [0, 10]
        assert [id(batch) for batch in inner.batches] == [id(batch) for batch in batches]
        assert all(batch.values.keys() == {"global_steps"} for batch in batches)

    def test_manager_skips_validation_and_survives_a_failed_check(self):
        inner = FakeInnerManager()
        hook = FakeHook(fail=True)
        manager = HealthAgentLoopManager(
            inner=inner,
            hook=hook,
            schedule=HealthSchedule(interval=10),
            step_reader=TensorDictStepReader(),
            logger=FakeLogger(),
        )

        manager.generate_sequences(FakeBatch({"global_steps": 11, "validate": True}))
        manager.generate_sequences(FakeBatch({"global_steps": 11}))

        assert hook.steps == []
        assert hook.errors == [(10, "boom")]
        assert len(inner.batches) == 2

    def test_manager_without_health_still_delegates(self):
        inner = FakeInnerManager()
        manager = HealthAgentLoopManager(
            inner=inner,
            hook=None,
            schedule=HealthSchedule(interval=10),
            step_reader=TensorDictStepReader(),
            logger=FakeLogger(),
        )
        batch = FakeBatch({"global_steps": 1})

        manager.generate_sequences(batch)

        assert inner.batches == [batch]

    def test_production_health_hook_constructs_the_real_factory(self):
        monkeypatch = self._monkeypatch
        hook = object()
        calls = []
        monkeypatch.setattr(
            health.HealthCheckFactory,
            "create",
            lambda self, config, verl_config, client: calls.append(
                (config, verl_config, client)
            ) or hook,
        )
        config = HealthConfig(True, "/data/slice.jsonl", "/runs/r1")
        assert health.HealthAgentLoopManager._hook(config, "verl", "client") is hook
        assert calls == [(config, "verl", "client")]

    def test_hook_records_audit_write_failure_without_changing_training_batch(self):
        tmp_path = self._tmp_path
        harness = HealthRunnerHarness()
        config = harness.config()
        writer = HealthMetricsWriter(
            output_dir=tmp_path,
            config=config,
            slice_signature="fixture-slice",
        )
        payload_directory = tmp_path / "health_payloads.jsonl"
        payload_directory.mkdir()
        hook = HealthCheckHook(
            runner=harness.runner(audit_writer=HealthAuditWriter(tmp_path)),
            writer=writer,
        )
        inner = FakeInnerManager()
        manager = HealthAgentLoopManager(
            inner=inner,
            hook=hook,
            schedule=HealthSchedule(interval=10),
            step_reader=TensorDictStepReader(),
            logger=FakeLogger(),
        )
        batch = FakeBatch({"global_steps": 1})

        manager.generate_sequences(batch)

        assert inner.batches == [batch]
        assert batch.values == {"global_steps": 1}
        rows = [
            json.loads(line)
            for line in (tmp_path / "health_metrics.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(rows) == 1
        assert rows[0]["data"]["health/n"] == 4
        assert rows[0]["data"]["health/audit_error_count"] == 4
        assert "IsADirectoryError" in rows[0]["data"]["health/audit_error"]
        assert "health/error" not in rows[0]["data"]


class FakeSliceReader:
    def __init__(self, rows):
        self.rows = rows
        self.paths = []

    def read(self, path):
        self.paths.append(path)
        return self.rows


class FakeSliceWriter:
    def __init__(self):
        self.entries = []
        self.output_path = None
        self.metadata = None
        self.metadata_path = None

    def write(self, entries, path):
        self.entries = list(entries)
        self.output_path = path

    def write_metadata(self, path, metadata):
        self.metadata_path = path
        self.metadata = dict(metadata)


class TestHealth6(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_build_command_freezes_the_first_n_rows_and_records_the_source(self):
        tmp_path = self._tmp_path
        rows = SliceRows()
        reader = FakeSliceReader([rows.make(0, "zero", "0"), rows.make(1, "one", "1")])
        writer = FakeSliceWriter()
        command = HealthSliceBuildCommand(reader=reader, writer=writer)
        output = tmp_path / "slice.jsonl"

        code = command.run(
            [
                "--source-parquet",
                "/data/test.parquet",
                "--output",
                str(output),
                "--size",
                "2",
            ]
        )

        assert code == 0
        assert [entry.question for entry in writer.entries] == ["zero", "one"]
        assert writer.output_path == output
        assert writer.metadata["source_parquet"] == "/data/test.parquet"
        assert writer.metadata["source_rows"] == 2
        assert writer.metadata["size"] == 2
        assert writer.metadata["prompt_name"] == "gen"
        assert len(writer.metadata["signature"]) == 64
        assert writer.metadata_path == output.with_suffix(".jsonl.meta.json")

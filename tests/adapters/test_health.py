import json

import pytest

from cygnus.adapters.health import (
    HealthAgentLoopManager,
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
from cygnus.adapters.scoring_segment import (
    ScoringSegmentConfig,
    ScoringSegmentRunner,
    TextGeneration,
)
from cygnus.reward.model import ParseStatus
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from scripts.build_health_slice import HealthSliceBuildCommand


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


def test_report_matches_worked_example_with_auroc_ties_and_ece_bins():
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


def test_report_puts_one_and_zero_on_the_ece_outer_edges():
    table = ObservationTable()
    observations = [
        table.make("g1", "r1", outcome=1, confidence=0.0),
        table.make("g1", "r2", outcome=0, confidence=1.0),
    ]

    report = HealthReportBuilder().build(observations, group_count=1)

    assert report.ece == pytest.approx(1.0)
    assert report.brier_score == pytest.approx(1.0)


def test_report_handles_empty_input_and_empty_groups():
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


def test_report_handles_all_wrong_and_all_right_groups():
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


def test_report_counts_zero_variance_groups_and_parse_failure_rates():
    table = ObservationTable()
    observations = [
        table.make(
            "g1", "r1", 1, 0.5, parse_status=ParseStatus.SUCCESS, reward=1.0
        ),
        table.make(
            "g1",
            "r2",
            0,
            0.5,
            parse_status=ParseStatus.REASKED_SUCCESS,
            reward=1.0,
        ),
        table.make(
            "g2", "r3", 0, 0.25, parse_status=ParseStatus.IMPUTED, reward=0.9
        ),
        table.make(
            "g2", "r4", 0, 0.75, parse_status=ParseStatus.SUCCESS, reward=1.1
        ),
    ]

    report = HealthReportBuilder().build(observations, group_count=3)

    assert report.zero_reward_variance_group_count == 1
    assert report.zero_reward_variance_group_fraction == pytest.approx(0.5)
    assert report.empty_group_count == 1
    assert report.parse_failure_rate_before == pytest.approx(0.5)
    assert report.parse_failure_rate_after == pytest.approx(0.25)


def test_schedule_runs_step_zero_and_every_interval_once():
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


def test_slice_builder_takes_the_first_n_rows_in_source_order():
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


def test_slice_loader_reads_jsonl_in_order_and_rejects_short_slices(tmp_path):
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


def test_health_config_reader_defaults_to_the_enabled_500_question_check():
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
    assert config.scoring_max_tokens == 512
    assert config.reask_max_tokens == 20


def test_health_config_reader_can_disable_the_check():
    config = HealthConfigReader().read({"CYGNUS_HEALTH_ENABLED": "0"})

    assert config.enabled is False


def test_metrics_writer_writes_step_keyed_lines_and_a_json_summary(tmp_path):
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
    report = HealthReportBuilder().build(
        [table.make("g1", "r1")], group_count=1
    )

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

    summary = json.loads(
        (tmp_path / "health_summary.json").read_text(encoding="utf-8")
    )
    assert summary["slice"]["signature"] == "abc123"
    assert summary["schedule"]["interval"] == 10
    assert [check["step"] for check in summary["checks"]] == [0, 10]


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
                return int(content.split("seed ", 1)[1].split("<", 1)[0])
        return -1


class FakeHealthGenerator:
    """Deterministic solve and scoring texts keyed by the per-rollout seed."""

    async def generate(self, prompt_ids, sampling_params):
        prompt = [int(token) for token in prompt_ids]
        if prompt[0] == 1:
            seed = int(sampling_params.get("seed", 0))
            token = 10 if seed in {43, 44} else 11
            return TextGeneration(text="", token_ids=(token, seed))
        if prompt[0] == 2:
            seed = prompt[1]
            texts = {
                43: "<confidence>0.8</confidence>",
                44: "bad",
                45: "<confidence>0.4</confidence>",
                46: "bad",
            }
            return TextGeneration(text=texts[seed], token_ids=(20,))
        if prompt[0] == 3:
            seed = prompt[1]
            text = "60" if seed == 44 else "bad"
            return TextGeneration(text=text, token_ids=(21,))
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
        )

    def runner(self):
        template = FakeHealthTemplate()
        generator = FakeHealthGenerator()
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
        )


def test_runner_reuses_the_reward_entry_and_imputes_within_a_group():
    import asyncio

    record = asyncio.run(HealthRunnerHarness().runner().run(step=0))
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


def test_step_reader_unwraps_non_tensor_step_and_validate():
    batch = FakeBatch(
        {"global_steps": NonTensor(11), "validate": NonTensor(False)}
    )

    assert TensorDictStepReader().read(batch) == (11, False)


def test_manager_runs_health_at_step_zero_and_every_interval():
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
    assert [id(batch) for batch in inner.batches] == [
        id(batch) for batch in batches
    ]
    assert all(batch.values.keys() == {"global_steps"} for batch in batches)


def test_manager_skips_validation_and_survives_a_failed_check():
    inner = FakeInnerManager()
    hook = FakeHook(fail=True)
    manager = HealthAgentLoopManager(
        inner=inner,
        hook=hook,
        schedule=HealthSchedule(interval=10),
        step_reader=TensorDictStepReader(),
        logger=FakeLogger(),
    )

    manager.generate_sequences(
        FakeBatch({"global_steps": 11, "validate": True})
    )
    manager.generate_sequences(FakeBatch({"global_steps": 11}))

    assert hook.steps == []
    assert hook.errors == [(10, "boom")]
    assert len(inner.batches) == 2


def test_manager_without_health_still_delegates():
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


def test_build_command_freezes_the_first_n_rows_and_records_the_source(tmp_path):
    rows = SliceRows()
    reader = FakeSliceReader(
        [rows.make(0, "zero", "0"), rows.make(1, "one", "1")]
    )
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



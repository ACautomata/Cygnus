import asyncio
import importlib.util
import json
import os
from pathlib import Path

import pytest

from cygnus.adapters.verl_reward import (
    RewardDiagnosticsLog,
    RewardDiagnosticsSummary,
    RewardEntryFactory,
    VerlRewardManager,
    VerlRolloutReader,
)
from cygnus.reward.calibration import Calibrator
from cygnus.reward.entry import RewardEntry
from cygnus.reward.model import (
    ConfidenceSource,
    ParseStatus,
    RewardConfig,
    RolloutRecord,
)
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.rules import (
    AnswerExtractor,
    FormatRule,
    OutcomeJudge,
    RewardFormula,
)
from tests.adapters.fakes import (
    FakeDataProto,
    FakeTensor,
    TokenTableTokenizer,
)

ROOT = Path(__file__).resolve().parents[2]


class ExternalModuleLoader:
    """Reproduce verl's custom module loader without registering the module.

    verl's ``load_extern_object`` executes the file through
    ``importlib.util.module_from_spec`` and leaves it out of ``sys.modules``.
    Python 3.10 dataclasses fail under this loader, so the reward adapter must
    stay dataclass-free.
    """

    def load(self, path):
        spec_name = f"custom_module_{hash(os.path.abspath(path))}"
        spec = importlib.util.spec_from_file_location(spec_name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def test_reward_adapter_loads_without_being_registered_in_sys_modules():
    module = ExternalModuleLoader().load(
        ROOT / "cygnus" / "adapters" / "verl_reward.py"
    )

    assert hasattr(module, "VerlRewardManager")
    assert hasattr(module, "RecordedScorer")

PROMPT = "\n\nPROBLEM: What is 1 + 1?\n\n"
SOLVE = "<think>1 + 1 = 2</think><answer>2</answer>"
BAD_SOLVE = "The answer is 2"


class RewardHarness:
    """Builds one fake rollout batch and the production reward adapter."""

    def __init__(self, response_text=SOLVE, question="What is 1 + 1?",
                 gold_answer="2", uid="group-1"):
        self.tokenizer = TokenTableTokenizer(
            {1: PROMPT, 2: response_text}
        )
        self.data = FakeDataProto(
            batch={
                "prompts": FakeTensor([[1]]),
                "responses": FakeTensor([[2]]),
                "attention_mask": FakeTensor([[1, 1]]),
            },
            non_tensor_batch={
                "uid": [uid],
                "reward_model": [{"style": "rule", "ground_truth": gold_answer}],
                "extra_info": [{"question": question}],
                "raw_prompt": [
                    [
                        {"role": "system", "content": "system prompt"},
                        {
                            "role": "user",
                            "content": f"\n\nPROBLEM: {question}\n\n",
                        },
                    ]
                ],
            },
        )

    def manager(self, diagnostics_path=None):
        return VerlRewardManager(
            config=None,
            tokenizer=self.tokenizer,
            reward_entry=RewardEntryFactory().create(ConfidenceSource.NONE),
            diagnostics=RewardDiagnosticsLog(diagnostics_path),
        )


def score(manager, data):
    return asyncio.run(manager.run_single(data))


def test_reader_converts_the_data_proto_row_into_a_rollout_record():
    harness = RewardHarness()

    records = VerlRolloutReader(harness.tokenizer).records(harness.data)

    assert len(records) == 1
    record = records[0]
    assert record.rollout_id == "group-1:0"
    assert record.group_id == "group-1"
    assert record.question == "What is 1 + 1?"
    assert record.solve_segment == SOLVE
    assert record.gold_answer == "2"


def test_reader_extracts_the_problem_from_the_raw_prompt_user_turn():
    harness = RewardHarness(question="What is 2 + 2?")
    harness.data.non_tensor_batch["extra_info"] = [{}]

    record = VerlRolloutReader(harness.tokenizer).records(harness.data)[0]

    assert record.question == "What is 2 + 2?"


def test_run_single_returns_format_and_outcome_reward(tmp_path):
    harness = RewardHarness()
    diagnostics = tmp_path / "diagnostics.jsonl"

    result = score(harness.manager(diagnostics), harness.data)

    assert result["reward_score"] == 1.0
    extra = result["reward_extra_info"]
    assert extra["format"] == 1
    assert extra["outcome"] == 1
    assert extra["acc"] == 1
    assert extra["brier_term"] == 0.0
    assert extra["confidence"] == -1.0
    assert extra["parse_status"] == ParseStatus.NOT_APPLICABLE.value


def test_run_single_gives_zero_when_the_solve_format_fails(tmp_path):
    harness = RewardHarness(response_text=BAD_SOLVE)

    result = score(
        harness.manager(tmp_path / "diagnostics.jsonl"), harness.data
    )

    assert result["reward_score"] == 0.0
    assert result["reward_extra_info"]["format"] == 0
    assert result["reward_extra_info"]["outcome"] == 0


def test_run_single_gives_half_credit_for_a_valid_but_wrong_answer(tmp_path):
    harness = RewardHarness(gold_answer="3")

    result = score(
        harness.manager(tmp_path / "diagnostics.jsonl"), harness.data
    )

    assert result["reward_score"] == 0.5
    assert result["reward_extra_info"]["format"] == 1
    assert result["reward_extra_info"]["outcome"] == 0


def test_diagnostics_log_keeps_one_audit_line_per_rollout(tmp_path):
    harness = RewardHarness()
    path = tmp_path / "diagnostics.jsonl"

    result = score(harness.manager(path), harness.data)

    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 1
    record = records[0]
    assert record["rollout_id"] == "group-1:0"
    assert record["group_id"] == "group-1"
    assert record["format"] == 1
    assert record["outcome"] == 1
    assert record["confidence"] is None
    assert record["parse_status"] == ParseStatus.NOT_APPLICABLE.value
    assert record["brier_term"] == 0.0
    assert record["reward"] == 1.0
    assert record["gold_answer"] == "2"


def test_assemble_rm_scores_places_each_score_at_its_last_valid_token():
    data = FakeDataProto(
        batch={
            "prompts": FakeTensor([[1, 1], [1, 1]]),
            "responses": FakeTensor([[2, 2, 0, 0], [2, 2, 2, 2]]),
            "attention_mask": FakeTensor(
                [[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]
            ),
        },
        non_tensor_batch={},
    )

    scores = VerlRewardManager.assemble_rm_scores(data, [1.0, 0.5])

    assert scores.data[0] == [0.0, 1.0, 0.0, 0.0]
    assert scores.data[1] == [0.0, 0.0, 0.0, 0.5]


def test_diagnostics_log_without_a_path_is_a_no_op():
    harness = RewardHarness()

    result = score(harness.manager(None), harness.data)

    assert result["reward_score"] == 1.0


def test_diagnostics_summary_of_an_empty_run_is_defined(tmp_path):
    summary = RewardDiagnosticsSummary(tmp_path).compute()

    assert summary["n"] == 0
    assert summary["accuracy"] is None
    assert summary["parse_status_counts"] == {}


def test_diagnostics_summary_reports_format_outcome_and_accuracy(tmp_path):
    path = tmp_path / "reward-diagnostics-1.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {
                    "group_id": "g1",
                    "parse_status": "not_applicable",
                    "format": 1,
                    "outcome": 1,
                    "brier_term": 0.0,
                    "reward": 1.0,
                },
                {
                    "group_id": "g1",
                    "parse_status": "not_applicable",
                    "format": 0,
                    "outcome": 0,
                    "brier_term": 0.0,
                    "reward": 0.0,
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )

    summary = RewardDiagnosticsSummary(tmp_path).compute()

    assert summary["n"] == 2
    assert summary["groups"] == 1
    assert summary["format_mean"] == 0.5
    assert summary["outcome_mean"] == 0.5
    assert summary["accuracy"] == 0.5
    assert summary["brier_mean"] == 0.0
    assert summary["reward_mean"] == 0.5
    assert summary["parse_status_counts"] == {"not_applicable": 2}


TABC_SOLVE = (
    "<think>1 + 1 = 2</think><answer>2</answer>"
    "<analysis>The arithmetic is direct.</analysis><confidence>0.8</confidence>"
)


def rlcr_manager(harness, source=ConfidenceSource.ROLLOUT_TAG, diagnostics=None):
    return VerlRewardManager(
        config=None,
        tokenizer=harness.tokenizer,
        diagnostics=RewardDiagnosticsLog(diagnostics),
        confidence_source=source,
    )


def test_rlcr_manager_reads_the_rollout_tag_without_a_scorer(tmp_path):
    harness = RewardHarness(response_text=TABC_SOLVE)

    result = score(
        rlcr_manager(harness, diagnostics=tmp_path / "diagnostics.jsonl"),
        harness.data,
    )

    assert result["reward_score"] == pytest.approx(1.48)
    extra = result["reward_extra_info"]
    assert extra["format"] == 1
    assert extra["outcome"] == 1
    assert extra["brier_term"] == pytest.approx(0.96)
    assert extra["confidence"] == pytest.approx(0.8)
    assert extra["parse_status"] == ParseStatus.SUCCESS.value


def test_rlcr_parse_failure_is_failed_with_a_zero_reward(tmp_path):
    solve = (
        "<think>1 + 1 = 2</think><answer>2</answer>"
        "<analysis>The arithmetic is direct.</analysis>"
        "<confidence>high</confidence>"
    )
    harness = RewardHarness(response_text=solve)

    result = score(
        rlcr_manager(harness, diagnostics=tmp_path / "diagnostics.jsonl"),
        harness.data,
    )

    assert result["reward_score"] == 0.0
    extra = result["reward_extra_info"]
    assert extra["format"] == 0
    assert extra["outcome"] == 0
    assert extra["brier_term"] == 0.0
    assert extra["confidence"] == -1.0
    assert extra["parse_status"] == ParseStatus.FAILED.value


def test_rlcr_out_of_unit_interval_tag_is_a_format_failure_like_the_paper():
    harness = RewardHarness(
        response_text=TABC_SOLVE.replace(
            "<confidence>0.8</confidence>", "<confidence>85</confidence>"
        )
    )

    result = score(rlcr_manager(harness), harness.data)

    assert result["reward_score"] == 0.0
    assert result["reward_extra_info"]["format"] == 0


def test_rlcr_does_not_impute_a_failed_group_member():
    entry = RewardEntryFactory().create(ConfidenceSource.ROLLOUT_TAG)
    records = [
        RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question="What is 1 + 1?",
            solve_segment=TABC_SOLVE,
            gold_answer="2",
        ),
        RolloutRecord(
            rollout_id="r2",
            group_id="g1",
            question="What is 1 + 1?",
            solve_segment=TABC_SOLVE.replace("<confidence>0.8</confidence>", ""),
            gold_answer="2",
        ),
    ]

    result = entry.score_batch(records)

    assert result.entries[0].diagnostic.parse_status is ParseStatus.SUCCESS
    assert result.entries[1].diagnostic.parse_status is ParseStatus.FAILED
    assert result.entries[1].diagnostic.confidence is None
    assert result.entries[1].reward == 0.0


def test_three_confidence_sources_share_one_entry_and_differ_only_in_config():
    factory = RewardEntryFactory()
    entries = {
        source: factory.create(source)
        for source in (
            ConfidenceSource.NONE,
            ConfidenceSource.ROLLOUT_TAG,
            ConfidenceSource.SCORING_SEGMENT,
        )
    }

    for source, entry in entries.items():
        assert type(entry) is RewardEntry
        assert entry.config == RewardConfig(source)
        assert isinstance(entry.rubric, Rubric)
        assert isinstance(entry.confidence_parser, ConfidenceParser)
        assert isinstance(entry.format_rule, FormatRule)
        assert isinstance(entry.answer_extractor, AnswerExtractor)
        assert isinstance(entry.outcome_judge, OutcomeJudge)
        assert isinstance(entry.reward_formula, RewardFormula)
        assert isinstance(entry.calibrator, Calibrator)

    assert entries[ConfidenceSource.NONE].config.format_variant == "ta"
    assert entries[ConfidenceSource.NONE].config.brier_coefficient == 0.0
    assert entries[ConfidenceSource.ROLLOUT_TAG].config.format_variant == "tabc"
    assert entries[ConfidenceSource.ROLLOUT_TAG].config.brier_coefficient == 0.5
    assert (
        entries[ConfidenceSource.SCORING_SEGMENT].config.format_variant == "ta"
    )
    assert (
        entries[ConfidenceSource.SCORING_SEGMENT].config.brier_coefficient
        == 0.5
    )


def test_environment_variable_selects_the_rlcr_confidence_source(monkeypatch):
    harness = RewardHarness(response_text=TABC_SOLVE)
    monkeypatch.setenv("CYGNUS_CONFIDENCE_SOURCE", "rollout_tag")

    manager = VerlRewardManager(
        config=None,
        tokenizer=harness.tokenizer,
        diagnostics=RewardDiagnosticsLog(None),
    )

    assert manager.coordinator is None
    assert manager.reward_entry is not None
    assert (
        manager.reward_entry.config.confidence_source
        is ConfidenceSource.ROLLOUT_TAG
    )


def scoring_manager(harness, config, group_size=2):
    return VerlRewardManager(
        config=config,
        tokenizer=harness.tokenizer,
        diagnostics=RewardDiagnosticsLog(None),
        confidence_source=ConfidenceSource.SCORING_SEGMENT,
        group_size=group_size,
    )


def test_scoring_segment_rejects_multiple_reward_workers():
    harness = RewardHarness()

    with pytest.raises(ValueError) as raised:
        scoring_manager(
            harness,
            {
                "reward": {"num_workers": 8},
                "actor_rollout_ref": {"rollout": {"n": 2}},
            },
        )

    message = str(raised.value)
    assert "group confidence imputation requires reward.num_workers=1" in message
    assert "reward.num_workers is 8" in message
    assert "Set reward.num_workers=1" in message


@pytest.mark.parametrize(
    "config",
    [
        {"actor_rollout_ref": {"rollout": {"n": 2}}},
        {
            "reward": {"num_workers": None},
            "actor_rollout_ref": {"rollout": {"n": 2}},
        },
    ],
)
def test_missing_reward_num_workers_is_treated_as_the_verl_default(config):
    harness = RewardHarness()

    with pytest.raises(ValueError) as raised:
        scoring_manager(harness, config)

    message = str(raised.value)
    assert "reward.num_workers is 8 (verl default)" in message
    assert "Set reward.num_workers=1" in message


def test_scoring_segment_accepts_one_reward_worker():
    harness = RewardHarness()

    manager = scoring_manager(
        harness,
        {
            "reward": {"num_workers": 1},
            "actor_rollout_ref": {"rollout": {"n": 2}},
        },
    )

    assert manager.coordinator is not None
    assert manager.coordinator.group_size == 2


@pytest.mark.parametrize(
    "source", [ConfidenceSource.NONE, ConfidenceSource.ROLLOUT_TAG]
)
def test_other_confidence_sources_ignore_reward_num_workers(source):
    harness = RewardHarness()

    manager = VerlRewardManager(
        config={"reward": {"num_workers": 8}},
        tokenizer=harness.tokenizer,
        diagnostics=RewardDiagnosticsLog(None),
        confidence_source=source,
    )

    assert manager.coordinator is None
    assert manager.reward_entry is not None


def test_a_group_size_of_one_needs_no_single_reward_worker():
    harness = RewardHarness()

    manager = scoring_manager(
        harness,
        {"reward": {"num_workers": 8}},
        group_size=1,
    )

    assert manager.coordinator is not None
    assert manager.coordinator.group_size == 1


def test_config_none_does_not_false_positive_when_reward_entry_is_injected():
    harness = RewardHarness()
    entry = RewardEntryFactory().create(ConfidenceSource.SCORING_SEGMENT)

    manager = VerlRewardManager(
        config=None,
        tokenizer=harness.tokenizer,
        reward_entry=entry,
        confidence_source=ConfidenceSource.SCORING_SEGMENT,
        diagnostics=RewardDiagnosticsLog(None),
    )

    assert manager.reward_entry is entry
    assert manager.coordinator is None

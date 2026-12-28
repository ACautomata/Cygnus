"""DAPO's overlong reward penalty in the Cygnus verl adapter.

The expected numbers come from the server's verl 0.9.0 source,
``verl/workers/reward_manager/dapo.py``:

    expected_len = max_resp_len - overlong_buffer_len
    exceed_len = valid_response_length - expected_len
    overlong_reward = min(-exceed_len / overlong_buffer_len * penalty_factor, 0)

The rubric-rlcr manager replaces verl's DAPO reward manager, so it must apply
the same formula when the recipe enables it.
"""

import asyncio
import json
from pathlib import Path

import pytest

from cygnus.adapters.verl_reward import (
    OverlongPenalty,
    RewardDiagnosticsLog,
    RewardEntryFactory,
    VerlRewardManager,
)
from cygnus.reward.model import ConfidenceSource
from tests.adapters.fakes import FakeDataProto, FakeTensor, TokenTableTokenizer
import unittest
import tempfile

PROMPT = "\n\nPROBLEM: What is 1 + 1?\n\n"
SOLVE = "<think>1 + 1 = 2</think><answer>2</answer>"
SCORING_TEXT = "<confidence>0.8</confidence>"


class OverlongConfig:
    """Dict-like stand-in for the fields the adapter reads from Hydra."""

    def __init__(self, reward_kwargs=None, max_response_length=4096):
        self.reward = {"reward_kwargs": dict(reward_kwargs or {})}
        self.max_response_length = max_response_length

    def get(self, key):
        if key == "reward":
            return self.reward
        if key == "data":
            return {"max_response_length": self.max_response_length}
        return None


class DapoConfigBuilder:
    """Builds the reward.reward_kwargs mapping in verl's DAPO shape."""

    def __init__(self):
        self.kwargs = {}

    def with_penalty(self, enable=True, buffer_len=1024,
                     penalty_factor=1.0, max_resp_len=4096, log=False):
        self.kwargs["overlong_buffer_cfg"] = {
            "enable": enable,
            "len": buffer_len,
            "penalty_factor": penalty_factor,
            "log": log,
        }
        self.kwargs["max_resp_len"] = max_resp_len
        return self

    def build(self, max_response_length=4096):
        return OverlongConfig(self.kwargs, max_response_length)


class OverlongHarness:
    """One fake rollout row with a four-token solve segment."""

    def __init__(self, response_length=4, scoring_text=None, uid="g1"):
        table = {1: PROMPT, 2: "", 3: SOLVE, 4: ""}
        responses = [3] + [2] * (response_length - 1)
        self.tokenizer = TokenTableTokenizer(table)
        self.data = FakeDataProto(
            batch={
                "prompts": FakeTensor([[1]]),
                "responses": FakeTensor([responses]),
                "attention_mask": FakeTensor([[1] + [1] * response_length]),
            },
            non_tensor_batch={
                "uid": [uid],
                "reward_model": [
                    {"style": "rule", "ground_truth": "2"}
                ],
                "extra_info": [{"question": "What is 1 + 1?"}],
                "tool_extra_fields": [
                    {
                        "scoring_text": scoring_text or "",
                        "scoring_parse_status": (
                            "success" if scoring_text else "missing"
                        ),
                    }
                ],
            },
        )

    def manager(self, config, diagnostics_path=None, scoring=False):
        return VerlRewardManager(
            config=config,
            tokenizer=self.tokenizer,
            reward_entry=None if scoring else (
                RewardEntryFactory().create(ConfidenceSource.NONE)
            ),
            diagnostics=RewardDiagnosticsLog(diagnostics_path),
            confidence_source=(
                ConfidenceSource.SCORING_SEGMENT if scoring else None
            ),
            group_size=1,
        )


class OverlongPenaltyScenario:
    def score(self, manager, data):
        return asyncio.run(manager.run_single(data))


scenario = OverlongPenaltyScenario()


class TestOverlongPenalty(unittest.TestCase):

    def _tmp_path(self):
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name).resolve()

    def test_penalty_matches_the_verl_dapo_formula(self):
        penalty = OverlongPenalty(
            enabled=True, buffer_len=20, penalty_factor=1.0, max_resp_len=100
        )

        assert penalty.adjust(80) == 0.0
        assert penalty.adjust(90) == pytest.approx(-0.5)
        assert penalty.adjust(100) == pytest.approx(-1.0)
        assert penalty.adjust(120) == pytest.approx(-2.0)

    def test_penalty_factor_scales_the_penalty(self):
        penalty = OverlongPenalty(
            enabled=True, buffer_len=20, penalty_factor=0.5, max_resp_len=100
        )

        assert penalty.adjust(90) == pytest.approx(-0.25)

    def test_disabled_penalty_is_a_no_op(self):
        penalty = OverlongPenalty(enabled=False, buffer_len=20,
                                  penalty_factor=1.0, max_resp_len=100)

        assert penalty.adjust(1000) == 0.0

    def test_config_parser_reads_verl_dapo_reward_kwargs(self):
        config = (
            DapoConfigBuilder()
            .with_penalty(
                enable=True,
                buffer_len=192,
                penalty_factor=1.0,
                max_resp_len=768,
                log=True,
            )
            .build()
        )

        penalty = OverlongPenalty.from_config(config)

        assert penalty.enabled is True
        assert penalty.buffer_len == 192
        assert penalty.penalty_factor == 1.0
        assert penalty.max_resp_len == 768
        assert penalty.log is True

    def test_config_parser_falls_back_to_the_data_response_length(self):
        config = OverlongConfig(
            {
                "overlong_buffer_cfg": {
                    "enable": True,
                    "len": 192,
                    "penalty_factor": 1.0,
                }
            },
            max_response_length=768,
        )

        penalty = OverlongPenalty.from_config(config)

        assert penalty.max_resp_len == 768

    def test_config_parser_of_none_is_disabled(self):
        penalty = OverlongPenalty.from_config(None)

        assert penalty.enabled is False
        assert penalty.adjust(4096) == 0.0

    def test_enabled_penalty_rejects_an_empty_buffer(self):
        config = (
            DapoConfigBuilder()
            .with_penalty(buffer_len=0, max_resp_len=768)
            .build()
        )

        with pytest.raises(ValueError, match="overlong_buffer"):
            OverlongPenalty.from_config(config)

    def test_run_single_applies_the_penalty_and_reports_it(self):
        tmp_path = self._tmp_path()
        harness = OverlongHarness(response_length=4)
        config = (
            DapoConfigBuilder()
            .with_penalty(buffer_len=2, max_resp_len=4)
            .build()
        )

        result = scenario.score(harness.manager(config), harness.data)

        assert result["reward_score"] == pytest.approx(0.0)
        extra = result["reward_extra_info"]
        assert extra["overlong_penalty"] == pytest.approx(-1.0)
        assert extra["reward"] == pytest.approx(0.0)

    def test_diagnostics_record_the_penalized_reward(self):
        tmp_path = self._tmp_path()
        harness = OverlongHarness(response_length=4)
        config = (
            DapoConfigBuilder()
            .with_penalty(buffer_len=2, max_resp_len=4)
            .build()
        )
        path = tmp_path / "diagnostics.jsonl"

        scenario.score(harness.manager(config, path), harness.data)

        row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        assert row["reward"] == pytest.approx(0.0)
        assert row["overlong_penalty"] == pytest.approx(-1.0)

    def test_scoring_segment_group_path_applies_the_penalty_once(self):
        tmp_path = self._tmp_path()
        harness = OverlongHarness(
            response_length=4, scoring_text=SCORING_TEXT
        )
        config = (
            DapoConfigBuilder()
            .with_penalty(buffer_len=2, max_resp_len=4)
            .build()
        )

        result = scenario.score(
            harness.manager(config, scoring=True), harness.data
        )

        # 0.5 format + 0.5 outcome + 0.5 * brier(1.0, 0.8) = 1.48, then -1.0.
        assert result["reward_score"] == pytest.approx(0.48)
        assert result["reward_extra_info"]["overlong_penalty"] == pytest.approx(
            -1.0
        )

    def test_manager_without_overlong_config_keeps_the_reward(self):
        tmp_path = self._tmp_path()
        harness = OverlongHarness(response_length=4)
        path = tmp_path / "diagnostics.jsonl"

        result = scenario.score(harness.manager(None, path), harness.data)

        assert result["reward_score"] == pytest.approx(1.0)
        assert result["reward_extra_info"]["overlong_penalty"] == 0.0
        row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        assert row["reward"] == pytest.approx(1.0)
        assert row["overlong_penalty"] == 0.0

import unittest
import tempfile
from pathlib import Path
import asyncio
import json

import pytest

from cygnus.adapters.verl_reward import (
    RecordedScorer,
    RewardDiagnosticsLog,
    RewardDiagnosticsSummary,
    RolloutScoreRecording,
    VerlRewardManager,
    VerlRolloutReader,
)
from cygnus.reward.model import ConfidenceSource, ParseStatus, RolloutRecord
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.scorer import ReaskRequest
from tests.adapters.fakes import (
    FakeDataProto,
    FakeTensor,
    TokenTableTokenizer,
)

PROMPT = "\n\nPROBLEM: What is 1 + 1?\n\n"
SOLVE = "<think>1 + 1 = 2</think><answer>2</answer>"


class GroupHarness:
    """Builds one-row DataProto doubles and a group-buffered reward manager."""

    def __init__(self, tokenizer_table=None):
        self.tokenizer = TokenTableTokenizer(
            tokenizer_table or {1: PROMPT, 2: SOLVE}
        )

    def data(
        self,
        uid="g1",
        session_id=0,
        scoring_text="",
        reask_text="",
        step=3,
        solve_segment=SOLVE,
    ):
        tokenizer = TokenTableTokenizer({1: PROMPT, 2: solve_segment})
        row = FakeDataProto(
            batch={
                "prompts": FakeTensor([[1]]),
                "responses": FakeTensor([[2]]),
                "attention_mask": FakeTensor([[1, 1]]),
            },
            non_tensor_batch={
                "uid": [uid],
                "session_id": [session_id],
                "global_steps": [step],
                "reward_model": [{"style": "rule", "ground_truth": "2"}],
                "extra_info": [{"question": "What is 1 + 1?"}],
                "raw_prompt": [
                    [
                        {"role": "system", "content": "system prompt"},
                        {
                            "role": "user",
                            "content": f"\n\nPROBLEM: What is 1 + 1?\n\n",
                        },
                    ]
                ],
                "tool_extra_fields": [
                    {"scoring_text": scoring_text, "reask_text": reask_text}
                ],
            },
        )
        return row, tokenizer

    def manager(self, group_size=3, diagnostics_path=None):
        return VerlRewardManager(
            config={
                "reward": {"num_workers": 1},
                "actor_rollout_ref": {"rollout": {"n": group_size}},
            },
            tokenizer=self.tokenizer,
            confidence_source=ConfidenceSource.SCORING_SEGMENT,
            group_size=group_size,
            group_timeout_s=5.0,
            diagnostics=RewardDiagnosticsLog(diagnostics_path),
        )


class ScorerHarness:
    """Builds a RecordedScorer over one recorded rollout."""

    def make(self):
        record = RolloutRecord(
            rollout_id="g1:0",
            group_id="g1",
            question="What is 1 + 1?",
            solve_segment=SOLVE,
            gold_answer="2",
        )
        recordings = {
            "g1:0": RolloutScoreRecording(
                score_text="<confidence>0.8</confidence>",
                reask_text="80",
            )
        }
        return RecordedScorer(recordings), record


class TestGroupScoring(unittest.TestCase):
    def _tmp_path(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_recorded_scorer_returns_the_recorded_texts(self):
        scorer, record = ScorerHarness().make()
        request = Rubric().scoring_request(record)
        reask = ReaskRequest(
            record=record,
            previous_response="previous",
            prompt=ConfidenceParser.REASK_PROMPT,
        )

        assert scorer.score(request) == "<confidence>0.8</confidence>"
        assert scorer.reask(reask) == "80"

    def test_recorded_scorer_returns_empty_text_for_an_unknown_rollout(self):
        scorer, _ = ScorerHarness().make()
        unknown = RolloutRecord(
            rollout_id="g1:9",
            group_id="g1",
            question="q",
            solve_segment=SOLVE,
            gold_answer="2",
        )

        assert scorer.score(Rubric().scoring_request(unknown)) == ""
        assert (
            scorer.reask(
                ReaskRequest(
                    record=unknown,
                    previous_response="",
                    prompt=ConfidenceParser.REASK_PROMPT,
                )
            )
            == ""
        )

    def test_reader_extracts_scoring_fields_session_and_step(self):
        harness = GroupHarness()
        row, tokenizer = harness.data(
            uid="g1",
            session_id=5,
            scoring_text="<confidence>0.6</confidence>",
            reask_text="60",
            step=9,
        )

        parsed = VerlRolloutReader(tokenizer).row(row[0], 0)

        assert parsed.record().rollout_id == "g1:5"
        assert parsed.recording.score_text == "<confidence>0.6</confidence>"
        assert parsed.recording.reask_text == "60"
        assert parsed.global_steps == 9

    def test_group_valid_confidence_mean_fills_the_failed_rollout(self):
        harness = GroupHarness()

        async def scenario():
            manager = harness.manager(group_size=3)
            rows = [
                harness.data(session_id=0, scoring_text="<confidence>0.6</confidence>")[0],
                harness.data(
                    session_id=1, scoring_text="bad", reask_text="bad"
                )[0],
                harness.data(session_id=2, scoring_text="<confidence>0.8</confidence>")[0],
            ]
            return await asyncio.gather(*(manager.run_single(row) for row in rows))

        results = asyncio.run(scenario())

        assert results[0]["reward_score"] == pytest.approx(1.42)
        assert results[1]["reward_score"] == pytest.approx(1.455)
        assert results[2]["reward_score"] == pytest.approx(1.48)
        assert results[1]["reward_extra_info"]["confidence"] == pytest.approx(0.7)
        assert (
            results[1]["reward_extra_info"]["parse_status"]
            == ParseStatus.IMPUTED.value
        )
        assert results[0]["reward_extra_info"]["confidence"] == pytest.approx(0.6)
        assert results[2]["reward_extra_info"]["confidence"] == pytest.approx(0.8)

    def test_group_with_no_valid_confidence_falls_back_to_half(self):
        harness = GroupHarness()

        async def scenario():
            manager = harness.manager(group_size=2)
            rows = [
                harness.data(session_id=0, scoring_text="bad", reask_text="bad")[0],
                harness.data(session_id=1, scoring_text="bad", reask_text="bad")[0],
            ]
            return await asyncio.gather(*(manager.run_single(row) for row in rows))

        results = asyncio.run(scenario())

        for result in results:
            assert result["reward_extra_info"]["confidence"] == pytest.approx(0.5)
            assert (
                result["reward_extra_info"]["parse_status"]
                == ParseStatus.IMPUTED.value
            )
            assert result["reward_score"] == pytest.approx(1.375)

    def test_group_waits_for_every_member_before_scoring(self):
        harness = GroupHarness()

        async def scenario():
            manager = harness.manager(group_size=2)
            first = asyncio.create_task(
                manager.run_single(
                    harness.data(session_id=0, scoring_text="<confidence>0.6</confidence>")[0]
                )
            )
            await asyncio.sleep(0.05)
            settled_without_the_group = first.done()
            second = asyncio.create_task(
                manager.run_single(
                    harness.data(session_id=1, scoring_text="<confidence>0.8</confidence>")[0]
                )
            )
            results = await asyncio.gather(first, second)
            return settled_without_the_group, results

        settled_early, results = asyncio.run(scenario())

        assert settled_early is False
        assert results[0]["reward_extra_info"]["confidence"] == pytest.approx(0.6)
        assert results[1]["reward_extra_info"]["confidence"] == pytest.approx(0.8)

    def test_a_late_member_of_a_flushed_group_is_scored_immediately(self):
        harness = GroupHarness()

        async def scenario():
            manager = harness.manager(group_size=2)
            early = await asyncio.gather(
                manager.run_single(
                    harness.data(session_id=0, scoring_text="<confidence>0.6</confidence>")[0]
                ),
                manager.run_single(
                    harness.data(session_id=1, scoring_text="<confidence>0.8</confidence>")[0]
                ),
            )
            late = await asyncio.wait_for(
                manager.run_single(
                    harness.data(session_id=2, scoring_text="bad", reask_text="bad")[0]
                ),
                timeout=1.0,
            )
            return early, late

        early, late = asyncio.run(scenario())

        assert early[0]["reward_extra_info"]["confidence"] == pytest.approx(0.6)
        assert early[1]["reward_extra_info"]["confidence"] == pytest.approx(0.8)
        assert late["reward_extra_info"]["confidence"] == pytest.approx(0.5)

    def test_group_diagnostics_are_written_once_per_group(self):
        tmp_path = self._tmp_path()
        harness = GroupHarness()
        path = tmp_path / "diagnostics.jsonl"

        async def scenario():
            manager = harness.manager(group_size=2, diagnostics_path=path)
            rows = [
                harness.data(session_id=0, scoring_text="<confidence>0.6</confidence>")[0],
                harness.data(session_id=1, scoring_text="<confidence>0.8</confidence>")[0],
            ]
            return await asyncio.gather(*(manager.run_single(row) for row in rows))

        asyncio.run(scenario())

        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        assert len(rows) == 2
        assert {row["rollout_id"] for row in rows} == {"g1:0", "g1:1"}
        assert all(row["global_steps"] == 3 for row in rows)
        assert {row["session_id"] for row in rows} == {0, 1}

    def test_summary_reports_reask_rates_confidence_distribution_and_scoring_cost(self):
        tmp_path = self._tmp_path()
        path = tmp_path / "reward-diagnostics-1.jsonl"
        rows = [
            {
                "group_id": "g1",
                "global_steps": 1,
                "parse_status": "success",
                "format": 1,
                "outcome": 1,
                "brier_term": 0.84,
                "reward": 1.42,
                "confidence": 0.6,
                "scoring_elapsed_s": 1.0,
                "solve_generate_s": 4.0,
                "scoring_generate_s": 1.0,
                "reask_generate_s": 0.0,
            },
            {
                "group_id": "g1",
                "global_steps": 1,
                "parse_status": "reasked_success",
                "format": 1,
                "outcome": 1,
                "brier_term": 0.64,
                "reward": 1.32,
                "confidence": 0.8,
                "scoring_elapsed_s": 1.5,
                "solve_generate_s": 4.0,
                "scoring_generate_s": 1.5,
                "reask_generate_s": 0.5,
            },
            {
                "group_id": "g2",
                "global_steps": 2,
                "parse_status": "imputed",
                "format": 1,
                "outcome": 0,
                "brier_term": 0.75,
                "reward": 1.375,
                "confidence": 0.5,
                "scoring_elapsed_s": 2.0,
                "solve_generate_s": 4.0,
                "scoring_generate_s": 2.0,
                "reask_generate_s": 1.0,
            },
        ]
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )

        summary = RewardDiagnosticsSummary(tmp_path).compute()

        assert summary["reask_parse_failure_rate_before"] == pytest.approx(2 / 3)
        assert summary["reask_parse_failure_rate_after"] == pytest.approx(1 / 3)
        assert summary["reask_recovery_rate"] == pytest.approx(0.5)
        assert summary["confidence_mean"] == pytest.approx(1.9 / 3)
        assert summary["confidence_histogram"]["0.4-0.6"] == 1
        assert summary["confidence_histogram"]["0.6-0.8"] == 1
        assert summary["confidence_histogram"]["0.8-1.0"] == 1
        assert summary["scoring_generate_sum_s"] == pytest.approx(4.5)
        assert summary["solve_generate_sum_s"] == pytest.approx(12.0)
        assert summary["scoring_share_of_generation"] == pytest.approx(
            4.5 / 16.5
        )
        assert summary["by_step"]["1"]["n"] == 2
        assert summary["by_step"]["2"]["n"] == 1

    def test_summary_counts_terminal_failed_parse_statuses(self):
        tmp_path = self._tmp_path()
        path = tmp_path / "reward-diagnostics-1.jsonl"
        rows = [
            {
                "group_id": "g1",
                "global_steps": 1,
                "parse_status": "success",
                "format": 1,
                "outcome": 1,
                "brier_term": 0.84,
                "reward": 1.42,
                "confidence": 0.6,
                "scoring_elapsed_s": 1.0,
                "solve_generate_s": 4.0,
                "scoring_generate_s": 1.0,
                "reask_generate_s": 0.0,
            },
            {
                "group_id": "g1",
                "global_steps": 1,
                "parse_status": "reasked_success",
                "format": 1,
                "outcome": 1,
                "brier_term": 0.64,
                "reward": 1.32,
                "confidence": 0.8,
                "scoring_elapsed_s": 1.5,
                "solve_generate_s": 4.0,
                "scoring_generate_s": 1.5,
                "reask_generate_s": 0.5,
            },
            {
                "group_id": "g2",
                "global_steps": 2,
                "parse_status": "imputed",
                "format": 1,
                "outcome": 0,
                "brier_term": 0.75,
                "reward": 1.375,
                "confidence": 0.5,
                "scoring_elapsed_s": 2.0,
                "solve_generate_s": 4.0,
                "scoring_generate_s": 2.0,
                "reask_generate_s": 1.0,
            },
            {
                "group_id": "g3",
                "global_steps": 3,
                "parse_status": "failed",
                "format": 1,
                "outcome": 0,
                "brier_term": 0.5,
                "reward": 1.25,
                "confidence": 0.0,
                "scoring_elapsed_s": 3.0,
                "solve_generate_s": 4.0,
                "scoring_generate_s": 2.0,
                "reask_generate_s": 1.0,
            },
        ]
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )

        summary = RewardDiagnosticsSummary(tmp_path).compute()

        assert summary["reask_parse_failure_rate_before"] == pytest.approx(3 / 4)
        assert summary["reask_parse_failure_rate_after"] == pytest.approx(1 / 2)
        assert summary["reask_recovery_rate"] == pytest.approx(1 / 3)

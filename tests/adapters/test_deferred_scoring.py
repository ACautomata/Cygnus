import json
import tempfile
import unittest

import pytest

from cygnus.adapters.deferred_scoring import (
    DeferredRow,
    DeferredRows,
    DeferredScoringConfig,
    DeferredScoringConfigReader,
    DeferredScoringEvidence,
    DeferredScoringPass,
    DeferredScoringRunner,
    DeferredScoringSummary,
    ScoredRow,
)
from cygnus.adapters.scoring_segment import ScoringSegmentResult
from cygnus.adapters.verl_reward import (
    RewardEntryFactory,
    RewardExtraInfo,
    RolloutScoreRecording,
    VerlRolloutRow,
)
from cygnus.hotpotqa.model import HotpotQaDeferredWeightPolicy
from cygnus.reward.entry import RolloutReward
from cygnus.reward.model import Diagnostic, ParseStatus

import asyncio
from cygnus.adapters.deferred_scoring import (
    CygnusDeferredScoringReplayBuffer,
)
from cygnus.adapters.deferred_sampling import (
    CygnusDeferredScoringReplayBuffer as EntryPointClass,
)
from cygnus.adapters.deferred_scoring import (
    CygnusDeferredScoringReplayBuffer as AdapterClass,
)

from pathlib import Path


TRACED_DEFERRED = "cygnus/adapters/deferred_scoring.py"


SOLVE_CORRECT = "<think>3 + 4 = 7</think><answer>7</answer>"
SOLVE_WRONG = "<think>3 + 4 = 8</think><answer>8</answer>"
MESSAGES = (
    {"role": "system", "content": "system prompt"},
    {"role": "user", "content": "\n\nPROBLEM: What is 3 + 4?\n\n"},
)


class DeferredRowFactory:
    """Builds deferred rows with explicit weight-step evidence."""

    def make(
        self,
        uid="g1",
        session=0,
        solve=SOLVE_CORRECT,
        gold="7",
        trainer_step=5,
        dataloader_step=4,
        solve_weight_step=3,
        solve_weight_step_max=3,
        response_length=10,
    ):
        row = VerlRolloutRow(
            rollout_id=f"{uid}:{session}",
            solve_segment=solve,
            question="What is 3 + 4?",
            gold_answer=gold,
            group_id=uid,
            index=0,
            session_id=session,
            global_steps=dataloader_step,
            recording=RolloutScoreRecording(),
        )
        return DeferredRow(
            row=row,
            messages=MESSAGES,
            trainer_step=trainer_step,
            dataloader_step=dataloader_step,
            solve_weight_step=solve_weight_step,
            solve_weight_step_max=solve_weight_step_max,
            response_length=response_length,
        )


class RecordingScoringRunner:
    """Async scoring double that returns scripted recordings per rollout."""

    def __init__(self, confidence_by_rollout):
        self.confidence_by_rollout = dict(confidence_by_rollout)
        self.rows = []
        self.calls = []

    async def score(self, rows):
        self.rows = list(rows)
        scored = []
        for row in rows:
            confidence = self.confidence_by_rollout.get(row.row.rollout_id)
            if confidence is None:
                recording = RolloutScoreRecording(
                    parse_status=ParseStatus.FAILED.value
                )
            else:
                recording = RolloutScoreRecording(
                    score_text=(
                        "<analysis>ok</analysis>"
                        f"<confidence>{confidence}</confidence>"
                    ),
                    parse_status=ParseStatus.SUCCESS.value,
                    scoring_elapsed_s=2.5,
                    scoring_generate_s=2.0,
                    scoring_prompt_tokens=120,
                    scoring_completion_tokens=30,
                )
            scored.append(
                ScoredRow(
                    deferred=row,
                    recording=recording,
                    weight_step=4,
                    reask_weight_step=None,
                    error=None,
                )
            )
        self.calls.append(list(rows))
        return scored


class FixedRowSource:
    """Row source double that returns a fixed list of deferred rows."""

    def __init__(self, rows):
        self.rows_to_return = list(rows)
        self.requests = []

    def rows(self, batch, trainer_step):
        self.requests.append((batch, trainer_step))
        return list(self.rows_to_return)


class RecordingSink:
    """Reward sink double that records every write."""

    def __init__(self):
        self.calls = []

    def write(self, batch, scored, entries):
        self.calls.append((batch, list(scored), list(entries)))


class RecordingEvidence:
    """Evidence double that records appended scored rows and rewards."""

    def __init__(self):
        self.calls = []

    def append(self, scored, entries):
        self.calls.append((list(scored), list(entries)))


class RecordingDiagnostics:
    """Diagnostics double that records rows and rewards."""

    def __init__(self):
        self.calls = []

    def append(self, rows, entries):
        self.calls.append((list(rows), list(entries)))


class PassHarness:
    def make(self, rows, confidences, config=None):
        runner = RecordingScoringRunner(confidences)
        source = FixedRowSource(rows)
        sink = RecordingSink()
        evidence = RecordingEvidence()
        diagnostics = RecordingDiagnostics()
        pass_ = DeferredScoringPass(
            config=config
            or DeferredScoringConfig(
                enabled=True,
                evidence_dir="",
                diagnostics_dir="",
            ),
            runner=runner,
            source=source,
            sink=sink,
            evidence=evidence,
            diagnostics=diagnostics,
            entry_factory=RewardEntryFactory(),
        )
        return pass_, runner, source, sink, evidence, diagnostics


class ScriptedSegmentRunner:
    """Scoring-segment double that returns or raises per rollout id."""

    def __init__(self, outcome_by_rollout):
        self.outcome_by_rollout = dict(outcome_by_rollout)
        self.requests = []

    async def score(self, messages, record):
        self.requests.append((list(messages), record))
        outcome = self.outcome_by_rollout[record.rollout_id]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class SegmentResultFactory:
    def make(self, confidence=0.8, status=ParseStatus.SUCCESS, weight=4):
        return ScoringSegmentResult(
            score_text=(
                "<analysis>ok</analysis>"
                f"<confidence>{confidence}</confidence>"
            ),
            reask_text="",
            confidence=confidence,
            parse_status=status,
            scoring_elapsed_s=2.5,
            scoring_generate_s=2.0,
            reask_generate_s=0.0,
            scoring_prompt_tokens=120,
            scoring_completion_tokens=30,
            weight_step=weight,
        )


class EvidenceHarness:
    """Builds scored rows and kernel rewards for the evidence writer."""

    def scored_row(self, uid="g1", session=0, solve_weight=3, score_weight=4):
        deferred = DeferredRowFactory().make(
            uid,
            session,
            trainer_step=5,
            dataloader_step=4,
            solve_weight_step=solve_weight,
            solve_weight_step_max=solve_weight,
        )
        return ScoredRow(
            deferred=deferred,
            recording=RolloutScoreRecording(
                score_text="<confidence>0.8</confidence>",
                parse_status=ParseStatus.SUCCESS.value,
                scoring_elapsed_s=1.5,
                scoring_generate_s=1.2,
                scoring_completion_tokens=20,
            ),
            weight_step=score_weight,
            reask_weight_step=None,
        )

    def reward(self, rollout_id="g1:0", reward=1.48, confidence=0.8):
        return RolloutReward(
            reward=reward,
            diagnostic=Diagnostic(
                rollout_id=rollout_id,
                format=1,
                outcome=1,
                confidence=confidence,
                parse_status=ParseStatus.SUCCESS,
                brier_term=0.96,
            ),
        )


class FakeInnerBuffer:
    """Replay-buffer double that returns fixed sampled data."""

    def __init__(self, batch, metrics):
        self.batch = batch
        self.metrics = metrics
        self.requests = []

    def sample(self, global_steps, partition_id, batch_size):
        self.requests.append((global_steps, partition_id, batch_size))
        return self.batch, self.metrics


class FakePass:
    """Deferred scoring pass double that records the run calls."""

    def __init__(self):
        self.calls = []

    def run(self, batch, trainer_step):
        self.calls.append((batch, trainer_step))


class FakePassFactory:
    """Pass factory double that records the trainer and config it received."""

    def __init__(self, pass_):
        self.pass_ = pass_
        self.creates = []

    def create(self, trainer, config):
        self.creates.append((trainer, config))
        return self.pass_


class FakeTrainer:
    """Trainer double exposing the bound refill method verl passes in."""

    def __init__(self):
        self.requests = []

    def _add_prompts_to_generate(self, count):
        self.requests.append(count)


class SamplerHarness:
    def make(self, enabled=True, partition="train"):
        inner = FakeInnerBuffer(batch={"keys": ["k1"]}, metrics={"m": 1})
        pass_ = FakePass()
        factory = FakePassFactory(pass_)
        trainer = FakeTrainer()
        config = DeferredScoringConfig(
            enabled=enabled, evidence_dir="", diagnostics_dir=""
        )

        sampler = CygnusDeferredScoringReplayBuffer(
            trainer_mode="colocate_async",
            trainer_config={},
            max_off_policy_threshold=8,
            max_off_policy_strategy="drop",
            sampler_kwargs={},
            refill_fn=trainer._add_prompts_to_generate,
            inner=inner,
            pass_factory=factory,
            config=config,
        )
        return sampler, inner, pass_, factory, trainer, config


class TestDeferredScoring(unittest.TestCase):
    def _tmp_path(self) -> Path:
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_config_reader_is_off_by_default(self):
        config = DeferredScoringConfigReader().read({})

        assert config == DeferredScoringConfig(
            enabled=False,
            evidence_dir="",
            diagnostics_dir="",
            max_tokens=512,
            reask_max_tokens=20,
            concurrency=64,
        )

    def test_config_reader_reads_the_launcher_environment(self):
        config = DeferredScoringConfigReader().read(
            {
                "CYGNUS_DEFERRED_SCORING": "1",
                "CYGNUS_DEFERRED_SCORING_DIR": "/runs/r1/deferred_scoring",
                "CYGNUS_DEFERRED_DIAGNOSTICS_DIR": "/runs/r1/reward_diagnostics",
                "CYGNUS_SCORING_MAX_TOKENS": "256",
                "CYGNUS_SCORING_REASK_MAX_TOKENS": "16",
                "CYGNUS_SCORING_CONCURRENCY": "32",
            }
        )

        assert config.enabled is True
        assert config.evidence_dir == "/runs/r1/deferred_scoring"
        assert config.diagnostics_dir == "/runs/r1/reward_diagnostics"
        assert config.max_tokens == 256
        assert config.reask_max_tokens == 16
        assert config.concurrency == 32

    def test_config_reader_rejects_a_non_positive_concurrency(self):
        with pytest.raises(ValueError):
            DeferredScoringConfigReader().read(
                {"CYGNUS_DEFERRED_SCORING": "1", "CYGNUS_SCORING_CONCURRENCY": "0"}
            )

    def test_pass_scores_the_group_then_writes_rewards_and_evidence(self):
        rows = [
            DeferredRowFactory().make(
                "g1", 0, SOLVE_CORRECT, trainer_step=5, solve_weight_step=3
            ),
            DeferredRowFactory().make(
                "g1", 1, SOLVE_CORRECT, trainer_step=5, solve_weight_step=2
            ),
            DeferredRowFactory().make(
                "g2",
                0,
                SOLVE_WRONG,
                trainer_step=5,
                solve_weight_step=3,
            ),
        ]
        harness = PassHarness()
        (
            pass_,
            runner,
            source,
            sink,
            evidence,
            diagnostics,
        ) = harness.make(
            rows,
            {"g1:0": 0.8, "g2:0": 0.2},
        )

        batch = object()
        pass_.run(batch, trainer_step=5)

        assert source.requests == [(batch, 5)]
        assert [row.row.rollout_id for row in runner.rows] == [
            "g1:0",
            "g1:1",
            "g2:0",
        ]

        entries = {entry.diagnostic.rollout_id: entry for entry in sink.calls[0][2]}
        assert entries["g1:0"].reward == pytest.approx(1.48)
        assert entries["g1:1"].reward == pytest.approx(1.48)
        assert entries["g2:0"].reward == pytest.approx(0.98)
        assert entries["g1:1"].diagnostic.parse_status is ParseStatus.IMPUTED
        assert entries["g1:1"].diagnostic.confidence == pytest.approx(0.8)

        evidence_rows, evidence_entries = evidence.calls[0]
        assert [row.deferred.row.rollout_id for row in evidence_rows] == [
            "g1:0",
            "g1:1",
            "g2:0",
        ]
        assert len(evidence_entries) == 3

        diagnostic_rows, diagnostic_entries = diagnostics.calls[0]
        assert [row.rollout_id for row in diagnostic_rows] == [
            "g1:0",
            "g1:1",
            "g2:0",
        ]
        assert len(diagnostic_entries) == 3
        assert diagnostic_rows[0].recording is evidence_rows[0].recording
        assert diagnostic_rows[0].recording.scoring_elapsed_s == pytest.approx(
            2.5
        )

    def test_pass_does_nothing_for_an_empty_batch(self):
        harness = PassHarness()
        pass_, runner, source, sink, evidence, diagnostics = harness.make([], {})

        pass_.run(object(), trainer_step=5)

        assert runner.rows == []
        assert sink.calls == []
        assert evidence.calls == []
        assert diagnostics.calls == []

    def test_runner_copies_scoring_fields_and_weight_steps(self):
        rows = [
            DeferredRowFactory().make("g1", 0),
            DeferredRowFactory().make("g1", 1),
        ]
        segment = ScriptedSegmentRunner(
            {
                "g1:0": SegmentResultFactory().make(confidence=0.8, weight=4),
                "g1:1": SegmentResultFactory().make(confidence=0.3, weight=5),
            }
        )
        runner = DeferredScoringRunner(
            scoring=segment,
            config=DeferredScoringConfig(
                enabled=True, evidence_dir="", diagnostics_dir=""
            ),
        )

        scored = asyncio.run(runner.score(rows))

        assert [item.deferred.row.rollout_id for item in scored] == [
            "g1:0",
            "g1:1",
        ]
        assert scored[0].recording.parse_status == ParseStatus.SUCCESS.value
        assert scored[0].recording.scoring_prompt_tokens == 120
        assert scored[0].recording.solve_generate_s == 0.0
        assert scored[0].weight_step == 4
        assert scored[1].weight_step == 5
        assert segment.requests[0][0] == list(MESSAGES)

    def test_runner_records_a_failed_generation_without_stopping_the_batch(self):
        rows = [
            DeferredRowFactory().make("g1", 0),
            DeferredRowFactory().make("g1", 1),
        ]
        segment = ScriptedSegmentRunner(
            {
                "g1:0": RuntimeError("server paused"),
                "g1:1": SegmentResultFactory().make(),
            }
        )
        runner = DeferredScoringRunner(
            scoring=segment,
            config=DeferredScoringConfig(
                enabled=True, evidence_dir="", diagnostics_dir=""
            ),
        )

        scored = asyncio.run(runner.score(rows))

        assert scored[0].error == "RuntimeError: server paused"
        assert scored[0].recording.parse_status == "error"
        assert scored[0].weight_step is None
        assert scored[1].error is None
        assert scored[1].recording.parse_status == ParseStatus.SUCCESS.value

    def test_evidence_records_both_weight_steps_for_every_rollout(self):
        tmp_path = self._tmp_path()
        scored = [
            EvidenceHarness().scored_row("g1", 0, solve_weight=3, score_weight=4),
            EvidenceHarness().scored_row("g1", 1, solve_weight=2, score_weight=4),
        ]
        entries = [
            EvidenceHarness().reward("g1:0"),
            EvidenceHarness().reward("g1:1"),
        ]
        path = tmp_path / "scoring_weights-1.jsonl"
        evidence = DeferredScoringEvidence(path)

        evidence.append(scored, entries)

        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        assert [row["rollout_id"] for row in rows] == ["g1:0", "g1:1"]
        assert rows[0]["trainer_step"] == 5
        assert rows[0]["dataloader_step"] == 4
        assert rows[0]["solve_weight_step"] == 3
        assert rows[0]["scoring_weight_step"] == 4
        assert rows[0]["solve_staleness_versions"] == 1
        assert rows[1]["solve_weight_step"] == 2
        assert rows[1]["solve_staleness_versions"] == 2
        assert rows[0]["reward"] == pytest.approx(1.48)
        assert rows[0]["confidence"] == pytest.approx(0.8)

    def test_evidence_summary_counts_stale_rollouts_and_pairs(self):
        tmp_path = self._tmp_path()
        scored = [
            EvidenceHarness().scored_row("g1", 0, solve_weight=3, score_weight=4),
            EvidenceHarness().scored_row("g1", 1, solve_weight=2, score_weight=4),
        ]
        entries = [
            EvidenceHarness().reward("g1:0"),
            EvidenceHarness().reward("g1:1"),
        ]
        path = tmp_path / "scoring_weights-1.jsonl"
        DeferredScoringEvidence(path).append(scored, entries)

        summary = DeferredScoringSummary(tmp_path).compute()

        assert summary["n"] == 2
        assert summary["rollouts_scored_after_generation_version"] == 2
        assert summary["solve_staleness_versions"]["mean"] == pytest.approx(1.5)
        assert summary["solve_staleness_versions"]["max"] == 2
        assert summary["weight_step_pairs"] == {"3->4": 1, "2->4": 1}
        assert summary["by_step"]["5"]["n"] == 2
        assert summary["by_step"]["5"]["rollouts_scored_after_generation_version"] == 2
        assert summary["by_step"]["5"]["reask_weight_steps"] == {}

    def test_sampler_delegates_then_scores_a_training_batch(self):
        sampler, inner, pass_, factory, trainer, config = SamplerHarness().make()

        batch, metrics = sampler.sample(
            global_steps=6, partition_id="train", batch_size=2
        )

        assert inner.requests == [(6, "train", 2)]
        assert batch == {"keys": ["k1"]}
        assert metrics == {"m": 1}
        assert factory.creates == [(trainer, config)]
        assert pass_.calls == [(batch, 6)]

    def test_sampler_does_not_score_validation_batches(self):
        sampler, inner, pass_, factory, _, _ = SamplerHarness().make()

        sampler.sample(global_steps=6, partition_id="val", batch_size=2)

        assert factory.creates == []
        assert pass_.calls == []

    def test_sampler_does_not_score_when_the_switch_is_off(self):
        sampler, _, pass_, factory, _, _ = SamplerHarness().make(enabled=False)

        sampler.sample(global_steps=6, partition_id="train", batch_size=2)

        assert factory.creates == []
        assert pass_.calls == []

    def test_rows_builder_keeps_generation_and_scoring_steps(self):
        row = DeferredRowFactory().make(
            "g1", 0, trainer_step=99, dataloader_step=4
        ).row
        rows = DeferredRows().build(
            trainer_step=5,
            rows=[row],
            messages=[MESSAGES],
            response_lengths=[10],
            tags=[
                {
                    "min_global_steps": 2,
                    "max_global_steps": 3,
                }
            ],
        )

        assert rows[0].trainer_step == 5
        assert rows[0].dataloader_step == 4
        assert rows[0].solve_weight_step == 2
        assert rows[0].solve_weight_step_max == 3
        assert rows[0].response_length == 10
        assert rows[0].messages == MESSAGES
        assert rows[0].row.global_steps == 5

    def test_rows_builder_tolerates_missing_weight_tags(self):
        row = DeferredRowFactory().make("g1", 0).row

        rows = DeferredRows().build(
            trainer_step=5,
            rows=[row],
            messages=[MESSAGES],
            response_lengths=[10],
            tags=[{}],
        )

        assert rows[0].solve_weight_step is None
        assert rows[0].solve_weight_step_max is None

    def test_reward_extra_info_matches_the_t5_reward_manager_fields(self):
        entry = EvidenceHarness().reward(
            "g1:0", reward=1.48, confidence=0.8
        )

        fields = RewardExtraInfo().fields(entry)

        assert fields == {
            "reward": 1.48,
            "format": 1,
            "outcome": 1,
            "acc": 1,
            "brier_term": 0.96,
            "overlong_penalty": 0.0,
            "confidence": 0.8,
            "parse_status": "success",
        }

    def test_custom_sampler_entry_point_reexports_the_same_class(self):
        assert EntryPointClass is AdapterClass

    def test_summary_keeps_reask_weight_next_to_its_trainer_step(self):
        tmp_path = self._tmp_path()
        scored = [EvidenceHarness().scored_row("g1", 0, solve_weight=3, score_weight=4)]
        scored[0] = ScoredRow(
            deferred=scored[0].deferred,
            recording=scored[0].recording,
            weight_step=4,
            reask_weight_step=4,
        )
        DeferredScoringEvidence(tmp_path / "scoring_weights-1.jsonl").append(
            scored, [EvidenceHarness().reward("g1:0")]
        )

        summary = DeferredScoringSummary(tmp_path).compute()

        assert summary["by_step"]["5"]["scoring_weight_steps"] == {"4": 1}
        assert summary["by_step"]["5"]["reask_weight_steps"] == {"4": 1}

    def test_reask_weight_from_another_step_fails_the_inner_version_policy(self):
        tmp_path = self._tmp_path()
        scored = [EvidenceHarness().scored_row("g1", 0, solve_weight=3, score_weight=4)]
        scored[0] = ScoredRow(
            deferred=scored[0].deferred,
            recording=scored[0].recording,
            weight_step=4,
            reask_weight_step=9,
        )
        DeferredScoringEvidence(tmp_path / "scoring_weights-1.jsonl").append(
            scored, [EvidenceHarness().reward("g1:0")]
        )
        summary = DeferredScoringSummary(tmp_path).compute()

        problems = HotpotQaDeferredWeightPolicy().validate(summary, 5)

        assert any(
            "reask_weight_steps='9'" in problem.message and "trainer policy 4" in problem.message
            for problem in problems
        )

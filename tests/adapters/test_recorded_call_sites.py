"""Adapters replay recorded scoring through the kernel batch-scoring module."""

import ast
import asyncio
from pathlib import Path
import tempfile
import unittest

import pytest

from cygnus.adapters.health_audit import (
    HealthAuditReader,
    HealthAuditWriter,
)
from cygnus.adapters.deferred_scoring import (
    DeferredScoringConfig,
    DeferredScoringPass,
)
from cygnus.adapters.health_reconciliation import HealthObservationReader
from cygnus.adapters.verl_reward import (
    GroupScoreCoordinator,
    RewardDiagnosticsLog,
    RolloutScoreRecording,
    VerlRolloutRow,
)
from cygnus.reward.model import (
    ConfidenceSource,
    RewardConfig,
    RewardShapeKind,
)
from tests.adapters.test_health import HealthRunnerHarness
from tests.adapters.test_health_audit import AuditFixture
from tests.adapters.test_deferred_scoring import (
    DeferredRowFactory,
    FixedRowSource,
    RecordingDiagnostics,
    RecordingEvidence,
    RecordingScoringRunner,
    RecordingSink,
)

from cygnus.adapters import health, health_audit


class ConfigOnlyEntryFactory:
    """Factory double that only resolves config, rejecting entry creation."""

    def __init__(self, config=None):
        self.configs = []
        self.config_result = config or RewardConfig(
            ConfidenceSource.SCORING_SEGMENT
        )

    def config(self, source, shape=None, tau=None):
        self.configs.append((source, shape, tau))
        return self.config_result

    def create(self, *args, **kwargs):
        raise AssertionError(
            "recorded replay must resolve config instead of creating an entry"
        )

    def configured_shape(self):
        return self.config_result.reward_shape

    def configured_tau(self):
        return self.config_result.reward_tau


class GroupCoordinatorHarness:
    """Builds rollout rows and a coordinator around an injected factory."""

    def row(self, rollout_id, score_text="<confidence>0.8</confidence>"):
        return VerlRolloutRow(
            rollout_id=rollout_id,
            solve_segment="<think>1 + 1 = 2</think><answer>2</answer>",
            question="What is 1 + 1?",
            gold_answer="2",
            group_id="g1",
            index=0,
            session_id=0,
            global_steps=3,
            recording=RolloutScoreRecording(
                score_text=score_text,
                parse_status="success",
            ),
        )

    def coordinator(self, factory):
        return GroupScoreCoordinator(
            entry_factory=factory,
            group_size=2,
            timeout_s=5.0,
            diagnostics=RewardDiagnosticsLog(None),
        )


ROOT = Path(__file__).resolve().parents[2]
ADAPTER_DIR = ROOT / "cygnus" / "adapters"
RECORDED_REPLAY_MODULES = (
    "verl_reward.py",
    "health.py",
    "health_audit.py",
    "health_reconciliation.py",
    "deferred_scoring.py",
)


class RecordedReplayScanner:
    """Checks the recorded replay call-site contract in one source file."""

    def __init__(self, path):
        self.path = path
        self.tree = ast.parse(path.read_text(encoding="utf-8"))

    def recorded_scorer_calls(self):
        return [
            node.lineno
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "RecordedScorer"
        ]

    def imported_names(self, module):
        names = set()
        for node in ast.walk(self.tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module == module
            ):
                names.update(alias.name for alias in node.names)
        return names


class TestRecordedCallSites(unittest.TestCase):
    def _tmp_path(self) -> Path:
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_group_coordinator_replays_through_the_config_interface(self):
        factory = ConfigOnlyEntryFactory()
        harness = GroupCoordinatorHarness()
        coordinator = harness.coordinator(factory)

        async def scenario():
            group = await asyncio.gather(
                coordinator.score(harness.row("g1:0")),
                coordinator.score(harness.row("g1:1")),
            )
            late = await asyncio.wait_for(
                coordinator.score(harness.row("g1:2")),
                timeout=1.0,
            )
            return group, late

        group, late = asyncio.run(scenario())

        assert [item.reward for item in group] == [
            pytest.approx(1.48),
            pytest.approx(1.48),
        ]
        assert late.reward == pytest.approx(1.48)
        assert len(factory.configs) == 2
        assert all(
            source is ConfidenceSource.SCORING_SEGMENT
            for source, _, _ in factory.configs
        )

    def test_health_check_runner_replays_through_the_config_interface(self):
        factory = ConfigOnlyEntryFactory()
        original = health.RewardEntryFactory
        health.RewardEntryFactory = lambda: factory
        try:
            check = asyncio.run(HealthRunnerHarness().runner().run(step=10))
        finally:
            health.RewardEntryFactory = original

        assert check.report.as_metrics()["health/n"] == 4
        assert factory.configs == [
            (ConfidenceSource.SCORING_SEGMENT, None, None)
        ]

    def test_health_audit_recorder_replays_through_the_config_interface(self):
        tmp_path = self._tmp_path()
        factory = ConfigOnlyEntryFactory()
        original_health = health.RewardEntryFactory
        original_audit = health_audit.RewardEntryFactory
        health.RewardEntryFactory = lambda: factory
        health_audit.RewardEntryFactory = lambda: factory
        try:
            check = asyncio.run(
                HealthRunnerHarness()
                .runner(audit_writer=HealthAuditWriter(tmp_path))
                .run(step=10)
            )
        finally:
            health.RewardEntryFactory = original_health
            health_audit.RewardEntryFactory = original_audit

        assert check.report.as_metrics()["health/n"] == 4
        assert len(
            HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=10)
        ) == 4
        assert factory.configs
        assert all(
            source is ConfidenceSource.SCORING_SEGMENT
            for source, _, _ in factory.configs
        )

    def test_health_observation_reader_replays_through_the_config_interface(self):
        tmp_path = self._tmp_path()
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        monkeypatch.delenv("CYGNUS_REWARD_SHAPE", raising=False)
        AuditFixture().save(tmp_path)
        reader = HealthAuditReader(tmp_path / "health_rollouts.jsonl")
        audits = reader.read(step=10)
        factory = ConfigOnlyEntryFactory()

        observations, _ = HealthObservationReader(
            entry_factory=factory
        ).observations(audits, reader)

        assert [item.reward for item in observations] == [
            audit.reward for audit in audits
        ]
        assert factory.configs == [
            (ConfidenceSource.SCORING_SEGMENT, RewardShapeKind.PAPER, None)
        ]

    def test_deferred_scoring_pass_replays_through_the_config_interface(self):
        rows = [DeferredRowFactory().make("g1", 0)]
        factory = ConfigOnlyEntryFactory()
        sink = RecordingSink()
        pass_ = DeferredScoringPass(
            config=DeferredScoringConfig(
                enabled=True,
                evidence_dir="",
                diagnostics_dir="",
            ),
            runner=RecordingScoringRunner({"g1:0": 0.8}),
            source=FixedRowSource(rows),
            sink=sink,
            evidence=RecordingEvidence(),
            diagnostics=RecordingDiagnostics(),
            entry_factory=factory,
        )

        pass_.run(object(), trainer_step=5)

        assert len(sink.calls[0][2]) == 1
        assert sink.calls[0][2][0].reward == pytest.approx(1.48)
        assert factory.configs == [
            (ConfidenceSource.SCORING_SEGMENT, None, None)
        ]

    def test_adapters_replay_recorded_scoring_through_the_kernel_module(self):
        offenders = []
        for name in RECORDED_REPLAY_MODULES:
            scanner = RecordedReplayScanner(ADAPTER_DIR / name)
            calls = scanner.recorded_scorer_calls()
            if calls:
                offenders.append((name, "RecordedScorer", calls))
            imported = scanner.imported_names("cygnus.reward.recorded")
            if "RecordedBatchScoring" not in imported:
                offenders.append((name, "RecordedBatchScoring", None))

        assert offenders == []

    def test_recorded_scoring_imports_bypass_the_verl_adapter(self):
        forbidden = {
            "RecordedScorer",
            "RolloutScoreRecording",
            "RewardEntryFactory",
        }
        paths = [
            ADAPTER_DIR / name
            for name in RECORDED_REPLAY_MODULES
            if name != "verl_reward.py"
        ]
        paths.append(ROOT / "cygnus" / "cli" / "audit_health.py")
        offenders = []
        for path in paths:
            scanner = RecordedReplayScanner(path)
            leaked = scanner.imported_names("cygnus.adapters.verl_reward")
            if leaked & forbidden:
                offenders.append((path.name, sorted(leaked & forbidden)))

        assert offenders == []

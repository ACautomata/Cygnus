"""verl adapter seam for the rubric-rlcr-st joint segment loss update."""

from pathlib import Path

import pytest

from cygnus.adapters.dual_segment_training import (
    DualSegmentBatchExpander,
    ExpandedSegmentBatch,
)
from cygnus.adapters.segment_loss_update import (
    SegmentGradientEvidenceCollector,
    SegmentLossUpdateAdapter,
    SegmentLossUpdateSeam,
    SegmentUpdateTelemetryFormatter,
    SegmentUpdateTelemetryLog,
)
from cygnus.reward.scoring_arm import ScoringTrainingConfig, SegmentType
from cygnus.reward.segment_loss import GradientEvidenceStatus
from tests.adapters.test_dual_segment_training import DualSegmentRolloutFixture
from tests.adapters.test_dual_segment_training import (
    RolloutHarness,
)

ROOT = Path(__file__).resolve().parents[2]
SYNC_LAUNCHER = ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh"






def test_adapter_assembles_the_joint_update_from_expanded_rows():
    expanded = SegmentLossUpdateFixture().expanded_batch()
    new_logprobs = SegmentLossUpdateFixture().new_logprobs_for(expanded)

    plan = SegmentLossUpdateAdapter().assemble(expanded, new_logprobs)

    assert plan.solve.effective_tokens == 6
    assert plan.scoring.effective_tokens == 4
    assert plan.joint.scoring_weight == 1.0
    assert plan.joint.total == pytest.approx(
        plan.solve.loss + plan.scoring.loss
    )
    assert plan.provenance["arm"] == "rubric-rlcr-st"
    assert plan.provenance["scoring_loss_weight"] == 1.0
    assert plan.provenance["loss_mode"] == "joint_token_mean"
    solve_telemetry, scoring_telemetry = plan.telemetry
    assert solve_telemetry.segment_type is SegmentType.SOLVE
    assert scoring_telemetry.segment_type is SegmentType.SCORING
    assert scoring_telemetry.rows == 2
    assert scoring_telemetry.unique_confidences == 2
    assert scoring_telemetry.gradient_evidence.status is (
        GradientEvidenceStatus.UNAVAILABLE
    )


def test_adapter_rejects_new_logprobs_that_do_not_match_the_rows():
    expanded = SegmentLossUpdateFixture().expanded_batch()

    with pytest.raises(ValueError, match="new_logprobs"):
        SegmentLossUpdateAdapter().assemble(
            expanded, SegmentLossUpdateFixture().new_logprobs_for(expanded)[:-1]
        )
    with pytest.raises(ValueError, match="new_logprobs"):
        SegmentLossUpdateAdapter().assemble(
            expanded,
            [(-0.1,)] + SegmentLossUpdateFixture().new_logprobs_for(expanded)[1:],
        )


def test_adapter_rejects_a_batch_without_segment_rows():
    expanded = ExpandedSegmentBatch(
        batch={}, non_tensor_batch={}, telemetry=(), missing_pairs=()
    )

    with pytest.raises(ValueError, match="segment rows"):
        SegmentLossUpdateAdapter().assemble(expanded, [])


def test_gradient_evidence_collector_marks_unavailable_without_a_provider():
    evidence = SegmentGradientEvidenceCollector().collect()

    assert [item.segment_type for item in evidence] == [
        SegmentType.SOLVE,
        SegmentType.SCORING,
    ]
    assert all(
        item.status is GradientEvidenceStatus.UNAVAILABLE for item in evidence
    )
    assert all(item.gradient_norm is None for item in evidence)
    assert all(item.reason for item in evidence)


def test_gradient_evidence_collector_reports_norms_when_available():
    norms = {SegmentType.SOLVE: 0.5, SegmentType.SCORING: 0.125}

    evidence = SegmentGradientEvidenceCollector(
        lambda segment_type: norms.get(segment_type)
    ).collect()

    assert evidence[0].status is GradientEvidenceStatus.AVAILABLE
    assert evidence[0].gradient_norm == pytest.approx(0.5)
    assert evidence[1].status is GradientEvidenceStatus.AVAILABLE
    assert evidence[1].gradient_norm == pytest.approx(0.125)


def test_gradient_evidence_collector_keeps_a_partial_gap_explicit():
    evidence = SegmentGradientEvidenceCollector(
        lambda segment_type: 0.5 if segment_type is SegmentType.SOLVE else None
    ).collect()

    assert evidence[0].status is GradientEvidenceStatus.AVAILABLE
    assert evidence[1].status is GradientEvidenceStatus.UNAVAILABLE
    assert evidence[1].gradient_norm is None


def test_telemetry_formatter_emits_per_segment_metrics_with_gap_status():
    expanded = SegmentLossUpdateFixture().expanded_batch()
    plan = SegmentLossUpdateAdapter().assemble(
        expanded, SegmentLossUpdateFixture().new_logprobs_for(expanded)
    )

    metrics = SegmentUpdateTelemetryFormatter().format(plan)

    assert metrics["segment/solve/effective_tokens"] == 6
    assert metrics["segment/scoring/effective_tokens"] == 4
    assert metrics["segment/scoring/rows"] == 2
    assert metrics["segment/scoring/unique_confidences"] == 2
    assert metrics["segment/scoring/nonzero_advantage_proportion"] == (
        pytest.approx(1.0)
    )
    assert metrics["segment/solve/gradient_norm_status"] == "unavailable"
    assert "segment/solve/gradient_norm" not in metrics
    assert metrics["segment/scoring/gradient_norm_status"] == "unavailable"
    assert metrics["segment/joint/loss"] == pytest.approx(plan.joint.total)
    assert metrics["segment/joint/scoring_weight"] == 1.0


def test_adapter_from_environment_only_activates_for_the_st_arm():
    with pytest.raises(ValueError, match="rubric-rlcr-st"):
        SegmentLossUpdateAdapter.from_environment({})

    adapter = SegmentLossUpdateAdapter.from_environment(
        {
            "CYGNUS_SCORING_ARM": "rubric-rlcr-st",
            "CYGNUS_SEGMENT_LOSS_MODE": "joint_token_mean",
            "CYGNUS_REWARD_SHAPE": "paper",
            "CYGNUS_CONFIDENCE_SOURCE": "scoring_segment",
        }
    )
    assert adapter.config.arm_name == "rubric-rlcr-st"
    assert adapter.config.scoring_loss_weight == 1.0

    with pytest.raises(ValueError, match="loss mode"):
        SegmentLossUpdateAdapter.from_environment(
            {
                "CYGNUS_SCORING_ARM": "rubric-rlcr-st",
                "CYGNUS_SEGMENT_LOSS_MODE": "merged_token_mean",
            }
        )


def test_launcher_configures_the_joint_segment_loss_only_for_the_st_arm():
    text = SYNC_LAUNCHER.read_text(encoding="utf-8")

    assert 'SEGMENT_LOSS_MODE="joint_token_mean"' in text
    assert 'export CYGNUS_SEGMENT_LOSS_MODE="${SEGMENT_LOSS_MODE}"' in text
    assert "SEGMENT_LOSS_MODE=${SEGMENT_LOSS_MODE}" in text
    assert "env_vars.CYGNUS_SEGMENT_LOSS_MODE=" in text
    assert "segment_loss_mode=${SEGMENT_LOSS_MODE}" in text
    # The old arm never sets the segment loss mode.
    assert text.count('SEGMENT_LOSS_MODE="joint_token_mean"') == 1


def test_seam_records_the_expanded_batch_with_the_integration_evidence_gap(
    tmp_path,
):
    expanded = SegmentLossUpdateFixture().expanded_batch()
    log = SegmentUpdateTelemetryLog(tmp_path / "segment_update.jsonl")
    seam = SegmentLossUpdateSeam(telemetry_log=log)

    payload = seam.record_expanded_batch(expanded)

    assert payload["actor_joint_loss_integration"] == "pilot_validation_required"
    assert payload["evidence_gap"]
    assert payload["rows"] == 4
    assert payload["segments"] == {"solve": 2, "scoring": 2}
    assert log.load() == [payload]


def test_seam_assembles_the_update_plan_and_logs_its_metrics(tmp_path):
    expanded = SegmentLossUpdateFixture().expanded_batch()
    log = SegmentUpdateTelemetryLog(tmp_path / "segment_update.jsonl")
    seam = SegmentLossUpdateSeam(telemetry_log=log)

    plan = seam.assemble_update_plan(expanded, SegmentLossUpdateFixture().new_logprobs_for(expanded))

    assert plan.provenance["actor_joint_loss_integration"] == (
        "pilot_validation_required"
    )
    assert plan.provenance["evidence_gap"]
    records = log.load()
    assert len(records) == 1
    assert records[0]["event"] == "update_plan"
    assert records[0]["metrics"]["segment/joint/loss"] == pytest.approx(
        plan.joint.total
    )
    assert records[0]["metrics"]["segment/solve/gradient_norm_status"] == (
        "unavailable"
    )


def test_seam_from_environment_only_activates_for_the_st_arm(tmp_path):
    with pytest.raises(ValueError, match="rubric-rlcr-st"):
        SegmentLossUpdateSeam.from_environment({})

    seam = SegmentLossUpdateSeam.from_environment(
        {
            "CYGNUS_SCORING_ARM": "rubric-rlcr-st",
            "CYGNUS_SEGMENT_LOSS_MODE": "joint_token_mean",
            "CYGNUS_REWARD_SHAPE": "paper",
            "CYGNUS_CONFIDENCE_SOURCE": "scoring_segment",
            "CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR": str(tmp_path),
        }
    )

    assert seam.adapter.config.arm_name == "rubric-rlcr-st"
    assert seam.telemetry_log.path == tmp_path / "segment_update_telemetry.jsonl"


def test_seam_records_per_group_segment_telemetry_with_failures_and_truncation(
    tmp_path,
):
    extra_fields_list, tokenizer = RolloutHarness().extra_fields(
        [
            DualSegmentRolloutFixture().solve_output([2, 3, 4]),
            DualSegmentRolloutFixture().solve_output([5, 3, 6]),
            DualSegmentRolloutFixture().solve_output([2, 3, 4]),
        ],
        [
            DualSegmentRolloutFixture().generation(0.8),
            DualSegmentRolloutFixture().generation(0.5, text="no protocol here"),
            DualSegmentRolloutFixture().generation(0.5, stop_reason="length"),
        ],
    )
    data = DualSegmentRolloutFixture().make_data_proto(
        extra_fields_list, [[2, 3, 4], [5, 3, 6], [2, 3, 4]]
    )
    expanded = DualSegmentBatchExpander(
        tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
    ).expand(data)
    log = SegmentUpdateTelemetryLog(tmp_path / "segment_update.jsonl")
    seam = SegmentLossUpdateSeam(telemetry_log=log)

    payload = seam.record_expanded_batch(expanded)

    telemetry = {item["segment_type"]: item for item in payload["telemetry"]}
    scoring = telemetry["scoring"]
    assert scoring["rows"] == 3
    assert scoring["effective_tokens"] == 2
    assert scoring["accepted"] == 1
    assert scoring["parse_failures"] == 1
    assert scoring["truncated"] == 1
    assert scoring["unique_confidences"] == 1
    assert scoring["nonzero_advantage_proportion"] == pytest.approx(1.0)
    assert log.load() == [payload]


class SegmentLossUpdateFixture:
    """Deterministic construction for this module's external-contract tests."""

    def expanded_batch(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4]), DualSegmentRolloutFixture().solve_output([5, 3, 6])],
            [DualSegmentRolloutFixture().generation(0.8), DualSegmentRolloutFixture().generation(0.5)],
        )
        data = DualSegmentRolloutFixture().make_data_proto(extra_fields_list, [[2, 3, 4], [5, 3, 6]])
        return DualSegmentBatchExpander(
            tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
        ).expand(data)

    def new_logprobs_for(self, expanded):
        return [
            tuple(row.old_logprobs)
            if row.segment_type is SegmentType.SOLVE
            else tuple(value - 0.1 for value in row.old_logprobs)
            for row in expanded.rows
        ]

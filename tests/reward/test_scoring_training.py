import pytest

from cygnus.reward.reflective import ScoringGateFailure
from cygnus.reward.scoring_training import ScoringRow, ScoringTrainingBatch


def valid(confidence: float) -> str:
    return (
        "<analysis>\n"
        "1. Uncertain reasoning: no uncertain step.\n"
        "2. Calculation fidelity: the arithmetic is checked.\n"
        "3. Independent verification: a second method agrees.\n"
        "4. Answer alignment: the answer matches the question.\n"
        "</analysis>\n"
        f"<confidence>{confidence}</confidence>"
    )


def test_batch_scores_each_row_through_the_gate_with_pure_brier_reward():
    rows = [
        ScoringRow("r1", "g1", valid(0.8), outcome=1),
        ScoringRow("r2", "g1", valid(0.2), outcome=0),
    ]

    result = ScoringTrainingBatch().score(rows)

    assert [entry.row.rollout_id for entry in result.rows] == ["r1", "r2"]
    assert result.rows[0].verdict.reward == pytest.approx(0.96)
    assert result.rows[0].verdict.loss_mask == 1
    assert result.rows[1].verdict.reward == pytest.approx(0.96)
    assert result.rows[1].verdict.loss_mask == 1


def test_invalid_rows_remain_visible_with_zero_reward_and_zero_loss_mask():
    rows = [
        ScoringRow("r1", "g1", valid(0.8), outcome=1),
        ScoringRow("r2", "g1", "no protocol here", outcome=1),
        ScoringRow("r3", "g1", valid(0.6), outcome=0, truncated=True),
    ]

    result = ScoringTrainingBatch().score(rows)

    assert [entry.row.rollout_id for entry in result.rows] == ["r1", "r2", "r3"]
    invalid = result.rows[1].verdict
    assert invalid.accepted is False
    assert invalid.reward == 0.0
    assert invalid.loss_mask == 0
    assert invalid.failure_reason is ScoringGateFailure.MISSING_ANALYSIS
    truncated = result.rows[2].verdict
    assert truncated.failure_reason is ScoringGateFailure.TRUNCATED
    assert truncated.loss_mask == 0


def test_invalid_rows_are_not_imputed_from_the_group():
    rows = [
        ScoringRow("r1", "g1", valid(0.8), outcome=1),
        ScoringRow("r2", "g1", "<analysis>1. a\n2. b\n3. c\n4. d\n</analysis>", outcome=1),
    ]

    result = ScoringTrainingBatch().score(rows)

    invalid = result.rows[1].verdict
    assert invalid.confidence is None
    assert invalid.reward == 0.0
    assert invalid.loss_mask == 0


def test_group_diagnostics_count_valid_failed_truncated_and_parse_failures():
    rows = [
        ScoringRow("r1", "g1", valid(0.8), outcome=1),
        ScoringRow("r2", "g1", valid(0.8), outcome=0),
        ScoringRow("r3", "g1", valid(0.4), outcome=0),
        ScoringRow("r4", "g1", "bad", outcome=1),
        ScoringRow("r5", "g1", valid(0.9), outcome=1, truncated=True),
    ]

    result = ScoringTrainingBatch().score(rows)

    (diagnostic,) = result.groups
    assert diagnostic.group_id == "g1"
    assert diagnostic.total == 5
    assert diagnostic.accepted == 3
    assert diagnostic.failed == 2
    assert diagnostic.truncated == 1
    assert diagnostic.parse_failures == 1
    assert diagnostic.unique_confidences == 2
    assert diagnostic.failure_reasons == (
        ScoringGateFailure.MISSING_ANALYSIS,
        ScoringGateFailure.TRUNCATED,
    )


def test_groups_are_reported_separately_in_first_seen_order():
    rows = [
        ScoringRow("r1", "g2", valid(0.8), outcome=1),
        ScoringRow("r2", "g1", valid(0.3), outcome=0),
        ScoringRow("r3", "g2", valid(0.5), outcome=0),
    ]

    result = ScoringTrainingBatch().score(rows)

    assert [group.group_id for group in result.groups] == ["g2", "g1"]
    g2 = result.groups[0]
    assert g2.total == 2
    assert g2.unique_confidences == 2
    assert result.groups[1].total == 1


def test_empty_batch_produces_no_rows_or_groups():
    result = ScoringTrainingBatch().score([])

    assert result.rows == ()
    assert result.groups == ()

"""Direct rules of the pure health attempt selection policy."""

import unittest
import pytest

from cygnus.health.attempts import LEGACY_ATTEMPT_ID, HealthAttemptSelection


class TestAttempts(unittest.TestCase):

    def test_latest_complete_attempt_supersedes_an_earlier_complete_attempt(self):
        first = {"step": 10, "attempt_id": "first", "data": {"health/n": 2}}
        second = {"step": 10, "attempt_id": "second", "data": {"health/n": 3}}

        selected, discarded = HealthAttemptSelection().select(
            [first, second], {"first": 2, "second": 3}
        )

        assert selected is second
        assert discarded == (
            {
                "attempt_id": "first",
                "record_count": 2,
                "reason": "superseded by a later complete attempt",
            },
        )

    def test_failed_aggregate_is_discarded_when_an_earlier_attempt_is_complete(self):
        complete = {"step": 10, "attempt_id": "complete", "data": {"health/n": 4}}
        failed = {
            "step": 10,
            "attempt_id": "failed",
            "data": {"health/n": 4, "health/error": "preempted"},
        }

        selected, discarded = HealthAttemptSelection().select(
            [complete, failed], {"complete": 4}
        )

        assert selected is complete
        assert discarded == (
            {
                "attempt_id": "failed",
                "record_count": 0,
                "reason": "preempted",
            },
        )

    def test_incomplete_aggregate_is_rejected_when_no_attempt_is_complete(self):
        failed = {
            "step": 10,
            "attempt_id": "failed",
            "data": {"health/n": 0, "health/error": "preempted"},
        }

        with pytest.raises(
            ValueError,
            match="no complete aggregate health attempt: failed: preempted",
        ):
            HealthAttemptSelection().select([failed])

    def test_aggregate_without_data_object_fails_count_validation(self):
        row = {"step": 10, "attempt_id": "bad"}

        with pytest.raises(
            ValueError, match="aggregate health/n must be an integer"
        ):
            HealthAttemptSelection().select([row])

    def test_audit_row_counts_reject_missing_and_extra_rows(self):
        complete = {"step": 10, "attempt_id": "a", "data": {"health/n": 4}}
        selection = HealthAttemptSelection()

        with pytest.raises(
            ValueError,
            match="no complete aggregate health attempt: a: "
            "missing audit rows: expected 4, found 3",
        ):
            selection.select([complete], {"a": 3})
        with pytest.raises(
            ValueError,
            match="no complete aggregate health attempt: a: "
            "duplicate or extra audit rows: expected 4, found 5",
        ):
            selection.select([complete], {"a": 5})

        selected, discarded = selection.select([complete], {"a": 4})
        assert selected is complete
        assert discarded == ()

    def test_audit_error_is_rejected_unless_counts_or_allow_flag_supply_it(self):
        row = {
            "step": 10,
            "attempt_id": "a",
            "data": {"health/n": 4, "health/audit_error": "gap"},
        }
        selection = HealthAttemptSelection()

        with pytest.raises(
            ValueError,
            match="no complete aggregate health attempt: a: gap",
        ):
            selection.select([row])

        selected, discarded = selection.select([row], allow_audit_errors=True)
        assert selected is row
        assert discarded == ()

        selected, discarded = selection.select([row], {"a": 4})
        assert selected is row
        assert discarded == ()

    def test_explicit_attempt_id_selects_the_match_and_discards_the_rest(self):
        first = {"step": 10, "attempt_id": "a", "data": {"health/n": 2}}
        second = {"step": 10, "attempt_id": "b", "data": {"health/n": 3}}

        selected, discarded = HealthAttemptSelection().select(
            [first, second], {"a": 2, "b": 3}, attempt_id="a"
        )

        assert selected is first
        assert discarded == (
            {
                "attempt_id": "b",
                "record_count": 3,
                "reason": "not the explicitly selected attempt",
            },
        )

    def test_explicit_attempt_id_errors_when_aggregate_or_audits_are_missing(self):
        row = {"step": 10, "attempt_id": "a", "data": {"health/n": 2}}
        selection = HealthAttemptSelection()

        with pytest.raises(ValueError, match="missing health attempt 'missing'"):
            selection.select([row], attempt_id="missing")

        with pytest.raises(
            ValueError,
            match="missing health audit attempt 'a'; "
            "aggregate-only history has no per-sample evidence",
        ):
            selection.select([row], {"b": 2}, attempt_id="a")

    def test_legacy_rows_cannot_duplicate_or_join_identified_attempts(self):
        legacy = {"step": 10, "data": {"health/n": 1}}
        identified = {"step": 10, "attempt_id": "a", "data": {"health/n": 1}}
        selection = HealthAttemptSelection()

        with pytest.raises(
            ValueError, match="duplicate legacy aggregate health row"
        ):
            selection.select([legacy, legacy])

        with pytest.raises(
            ValueError,
            match="cannot select unidentified legacy attempt beside "
            "identified attempts",
        ):
            selection.select([legacy, identified])

        with pytest.raises(ValueError, match="missing health attempt 'a'"):
            selection.select([legacy], attempt_id="a")

        selected, discarded = selection.select([legacy])
        assert selected is legacy
        assert discarded == ()

        selected, discarded = selection.select(
            [legacy], attempt_id=LEGACY_ATTEMPT_ID
        )
        assert selected is legacy
        assert discarded == ()

    def test_explicit_attempt_discards_unidentified_legacy_audit_rows(self):
        identified = {"step": 10, "attempt_id": "a", "data": {"health/n": 1}}

        selected, discarded = HealthAttemptSelection().select(
            [identified],
            {"a": 1, LEGACY_ATTEMPT_ID: 2},
            attempt_id="a",
        )

        assert selected is identified
        assert discarded == (
            {
                "attempt_id": LEGACY_ATTEMPT_ID,
                "record_count": 2,
                "reason": "unidentified legacy audit rows cannot join the "
                "explicit attempt",
            },
        )

    def test_audit_rows_without_aggregate_are_reported_as_interrupted(self):
        complete = {"step": 10, "attempt_id": "complete", "data": {"health/n": 4}}

        selected, discarded = HealthAttemptSelection().select(
            [complete], {"complete": 4, "killed": 1}
        )

        assert selected is complete
        assert discarded == (
            {
                "attempt_id": "killed",
                "record_count": 1,
                "reason": "no aggregate row; interrupted",
            },
        )

    def test_aggregate_only_flag_rechecks_the_last_incomplete_aggregate(self):
        failed = {
            "step": 10,
            "attempt_id": "failed",
            "data": {"health/n": 0, "health/error": "preempted"},
        }
        selection = HealthAttemptSelection()

        with pytest.raises(
            ValueError,
            match="no complete aggregate health attempt: failed: preempted",
        ):
            selection.select([failed])

        with pytest.raises(
            ValueError, match="health attempt is incomplete: preempted"
        ):
            selection.select([failed], allow_aggregate_only=True)

    def test_aggregate_identifiers_and_counts_are_validated(self):
        selection = HealthAttemptSelection()
        row = {"step": 10, "attempt_id": "a", "data": {"health/n": 1}}

        with pytest.raises(
            ValueError, match="duplicate aggregate health attempt: a"
        ):
            selection.select([row, row])

        with pytest.raises(
            ValueError, match="health aggregate attempt_id must not be empty"
        ):
            selection.select(
                [{"step": 10, "attempt_id": "", "data": {"health/n": 1}}]
            )

        with pytest.raises(
            ValueError, match="aggregate health/n must be an integer"
        ):
            selection.select(
                [{"step": 10, "attempt_id": "a", "data": {"health/n": "many"}}]
            )

        assert selection.identify({}) == LEGACY_ATTEMPT_ID
        assert selection.identify({"attempt_id": "named"}) == "named"

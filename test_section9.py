"""Offline unit tests for Section 9 session quota guard and verified units metering."""

import unittest

from app import (
    MAX_SESSION_RUNS,
    count_verified_units,
    has_session_quota,
    increment_session_runs,
)


class TestSection9QuotaAndMetering(unittest.TestCase):
    def test_session_quota_allows_10_runs_and_blocks_11th(self) -> None:
        self.assertEqual(MAX_SESSION_RUNS, 10)
        session_state: dict[str, int] = {}

        for expected_count in range(1, MAX_SESSION_RUNS + 1):
            self.assertTrue(has_session_quota(session_state))
            self.assertEqual(increment_session_runs(session_state), expected_count)

        self.assertFalse(has_session_quota(session_state))

    def test_count_verified_units_counts_only_approved_statuses(self) -> None:
        records = [
            {"status": "AUTO_APPROVE"},
            {"status": "HUMAN_APPROVED"},
            {"status": "PENDING_HUMAN_REVIEW"},
            {"status": "REJECT"},
            {"status": "HUMAN_REJECTED"},
            {"status": "AUTO_APPROVE"},
        ]
        self.assertEqual(count_verified_units(records), 3)


if __name__ == "__main__":
    unittest.main()

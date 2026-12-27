"""Portable release checks with zero network or private input requirements."""
import unittest
from unittest.mock import patch

from scripts.lc_evidence import supplement_20261227 as s


class SupplementChecks(unittest.TestCase):
    def test_snapshot(self):
        report = s.verify()
        self.assertEqual(sum(report["rows"].values()), 477)
        self.assertEqual(set(report["input_sha256_lf"]), {f for fs in s.INPUTS.values() for f in fs})

    def test_public_index_rejects_observations(self):
        rows = s.read(s.INDEX)
        rows[0]["value"] = "private"
        with self.assertRaisesRegex(ValueError, "column"):
            s.coverage(rows)

    def test_duplicate_is_not_a_new_observation(self):
        rows = s.read(s.INDEX)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            s.coverage(rows + [dict(rows[0])])

    def test_trade_flow_cannot_be_omitted(self):
        rows = s.read(s.INDEX)
        next(r for r in rows if r["series"] == "trade")["field"] = "total"
        with self.assertRaisesRegex(ValueError, "trade coverage"):
            s.coverage(rows)

    def test_missing_release_date_cannot_be_promoted(self):
        rows = s.read(s.INDEX)
        next(r for r in rows if r["status"] == "date_mismatch")["status"] = "strict"
        with self.assertRaisesRegex(ValueError, "use flags"):
            s.coverage(rows)

    def test_do_not_write_query_inside_repo(self):
        with patch.object(s, "urlopen") as send:
            with self.assertRaisesRegex(ValueError, "outside"):
                s.query_un(s.CAT / "raw")
            send.assert_not_called()

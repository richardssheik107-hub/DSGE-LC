"""Synthetic and portable checks for the separate #892 recovery solvers."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence.dispatch_hours_recovery import (
    PUBLIC, bracket_setting, dated_numbers, drop_mask, isolated, oracle, split_challenge, verify,
)
from scripts.lc_evidence.record import read


def boxes(rows):
    return tuple(np.asarray(t, dtype=float).reshape(-1,1) for t in zip(*rows,strict=True))


class RecoveryTest(unittest.TestCase):
    def check_pair(self, raw, rule, expected):
        lo, hi = boxes(raw)
        use = drop_mask(lo, hi)
        for edition in "AB":
            self.assertEqual(oracle(lo, hi, use, rule, 0, edition)[0], expected)
        return lo,hi,use

    def test_single_active_trough_exact_ratio(self):
        lo,hi,use = self.check_pair([(10,10),(6,6),(7,7)], .25, True)
        self.check_pair([(10,10),(6,6),(7,7)], .249, False)
        for ed in "AB":
            fit = bracket_setting(lo,hi,use,ed)
            self.assertTrue(fit["feasible"])
            self.assertAlmostEqual(.25,fit["min_fraction"][1],places=7)
        bound, = isolated(lo,hi,use,("a","b","c"),("route",))
        self.assertEqual(bound["equal_ratio"],[.25,.25])

    def test_ambiguous_drop_and_absent_recovery_do_not_limit(self):
        lo,hi,use = self.check_pair([(10,11),(9,10),(12,13)], 0, True)
        self.assertFalse(use.any())
        lo,hi,use = self.check_pair([(10,10),(8,8),(7,7)], 0, True)
        bound, = isolated(lo,hi,use,("a","b","c"),("route",))
        self.assertEqual(bound["equal_ratio"],[-.5,-.5])
        for ed in "AB":
            self.assertEqual(bracket_setting(lo,hi,use,ed)["min_fraction"],[0.,0.])

    def test_rebound_beyond_pre_drop_yields_empty_set(self):
        lo,hi,use = self.check_pair([(10,10),(6,6),(12,12)], 1, False)
        for edition in "AB":
            fit = bracket_setting(lo,hi,use,edition)
            self.assertFalse(fit["feasible"])
            self.assertAlmostEqual(fit["extra"][1],2.,places=6)

    def test_two_tests_share_the_intermediate_level(self):
        lo, hi, use = self.check_pair([(10,10),(5,5),(6,10),(5,5),(6.5,6.5)], .4, False)
        np.testing.assert_array_equal(np.flatnonzero(use),[2,4])
        for ed in "AB":
            for omit in (2,4):
                single = use.copy()
                single[omit] = False
                self.assertTrue(oracle(lo,hi,single,.4,0,ed)[0])
            _, report = split_challenge(lo,hi,("a","b","c","d","e"),"c",("route",),ed)
            self.assertTrue(report["no_retune_transfer"]["any_training_setting_survives"])
            self.assertFalse(report["no_retune_transfer"]["smallest_training_setting_survives"])

    def test_flows_from_date_strings_are_unambiguous(self):
        row = "graph 0 2024/3/31  1 2 3 4 5"
        self.assertEqual(dated_numbers(row),{"2024-03":["1","2","3","4","5"]})
        with self.assertRaises(ValueError):
            dated_numbers("2024/3/30 1 2")
        with self.assertRaises(ValueError):
            dated_numbers(row + "\n" + row)

    def test_portable_certificate_rejects_changed_lineage_or_count(self):
        record = read(PUBLIC)
        self.assertEqual(verify(record)["fits"],30)
        corrupt = deepcopy(record)
        corrupt["source"]["three_route_pdf"] = "0"*64
        with self.assertRaises(ValueError):
            verify(corrupt)
        corrupt = deepcopy(record)
        corrupt["aggregate"]["single29:month:0.5"]["windows"]["holdout"]["triggers"]["sc"] += 1
        with self.assertRaises(ValueError):
            verify(corrupt)


if __name__ == "__main__":
    unittest.main()

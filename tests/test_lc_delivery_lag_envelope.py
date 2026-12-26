"""Small synthetic supports. No archives, solved trees or survey inputs."""
import unittest
from tests.lc_live_highs import setUpModule  # Isolate the process-wide HiGHS scheduler.

import numpy as np

from scripts.lc_evidence import delivery_lag_envelope as e


def point(a, b):
    return [a, b, a-b, a-b-.05]


def evaluate(rows, a, b):
    return e.day(np.array([point(*z) for z in rows]), np.array(point(a, b)))


def synthetic():
    records, panel = {}, {}
    for d in e.lag.DAYS:
        n = 8**(e.lag.market.opening(d)[1]-1)
        panel[d] = dict(cover=1.1, steel=0., primary=1., stock=np.log(1.1))
        records[d] = {}
        for i in range(8):
            previous = 1. if i < 4 else 3.
            a = .8 if i < 4 else 1.2
            pairs = {}
            for arm, b in (('544', -.1), ('558', .1)):
                delivery = previous*(a-b-.05)
                fields = dict(output=a*previous, opening=previous, closing=previous*(1+b),
                              physical=previous*b, log_output=np.log(a), loss=.05*previous,
                              delivery=delivery, due=.2, ds=delivery-.2)
                pairs[arm] = dict(values={k:np.full(n, v) for k, v in fields.items()})
            records[d][i] = pairs
    return records, panel


class LagEnvelopeTest(unittest.TestCase):
    def test_joint_interpolation_without_any_original_hit(self):
        c = evaluate([(.8, -.1), (1.2, .3)], 1., .1)
        self.assertEqual(c['production_at_branch'], 0)
        self.assertEqual(c['change_at_branch'], 0)
        self.assertEqual(c['joint_at_branch'], 0)
        self.assertEqual(c['joint_in_hull'], 1)
        self.assertEqual(c['fixed_exit_match'], 1)
        self.assertEqual(c['fixed_direction_feasible'], 1)

    def test_marginal_ranges_do_not_imply_joint_membership(self):
        c = evaluate([(.8, -.1), (1.2, .3)], .85, .25)
        self.assertEqual(c['marginals_only'], 1)
        self.assertEqual(c['fixed_exit_too_high'], 1)
        self.assertEqual(c['fixed_direction_impossible'], 1)
        self.assertEqual(c['fixed_direction_feasible'], 0)
        self.assertEqual(c['direction_only'], 0)

    def test_magnitude_only_and_model_exit_too_low(self):
        c = evaluate([(.8, .2), (1.2, .2)], 1., .1)
        self.assertEqual(c['fixed_exit_too_low'], 1)
        self.assertEqual(c['fixed_exit_match'], 0)
        self.assertEqual(c['direction_only'], 1)
        self.assertEqual(c['fixed_direction_feasible'], 1)

    def test_flat_band_and_exact_production_repeated(self):
        rows = [(1., -.1), (1., .2), (1., -.1), (.75, .1)]
        lower, upper = e.extrema(np.array([point(*r) for r in rows]), 1.)
        np.testing.assert_allclose(lower, [-.1, .8])
        np.testing.assert_allclose(upper, [.2, 1.1])
        self.assertEqual(evaluate(rows, 1., 0.)['fixed_direction_feasible'], 1)
        c = evaluate([(1., -.1)], 1., 0.)
        self.assertEqual(c['fixed_direction_impossible'], 1)

    def test_exact_match_and_strict_production_gate(self):
        c = evaluate([(1., -.1)], 1., -.1)
        self.assertEqual(c['joint_at_branch'], 1)
        self.assertEqual(c['fixed_direction_feasible'], 1)
        c = evaluate([(.8, -.1), (.9, .1)], 1., .05)
        self.assertEqual(c['production_unreachable'], 1)
        self.assertEqual(c['fixed_direction_impossible'], 0)
        self.assertEqual(c['fixed_exit_too_high']+c['fixed_exit_too_low'], 0)

    def test_enumeration_captures_more_than_exact_rows(self):
        rows = [(.8, -.3), (1., .1), (1.2, -.1), (1.2, .3)]
        low, high = e.extrema(np.array([point(*r) for r in rows]), 1.)
        np.testing.assert_allclose(low, [-.2, .9])
        np.testing.assert_allclose(high, [.1, 1.2])
        self.assertEqual(evaluate(rows, 1., -.05)['fixed_direction_feasible'], 1)

    def test_full_window_own_denominators_and_private_boundaries(self):
        records, panel = synthetic()
        report = e.summarize(records, panel)
        self.assertEqual(set(report), {'544', '571'})
        self.assertEqual(report['544']['fixed_exit_too_high'], 22)
        self.assertEqual(report['544']['fixed_direction_impossible'], 22)
        self.assertEqual(report['571']['fixed_exit_match'], 22)
        self.assertEqual(report['571']['joint_in_hull'], 22)
        for item in report.values():
            self.assertTrue(all(type(v) is int and 0 <= v <= 22 for v in item.values()))
            self.assertFalse(set(item) & set(records))

    def test_missing_support_and_inconsistent_exit(self):
        records, panel = synthetic()
        d = e.lag.DAYS[0]
        records[d][0]['544']['values']['ds'][0] += .01
        with self.assertRaisesRegex(ValueError, 'flexible delivery'):
            e.summarize(records, panel)
        del records[d][0]
        with self.assertRaisesRegex(ValueError, 'Complete'):
            e.summarize(records, panel)
        with self.assertRaisesRegex(ValueError, 'Survey net exit'):
            e.day(np.array([point(1., 0.)]), np.array([1., .1, .7, .6]))

"""Synthetic tests of #671, with all quantities scaled by parent production."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_gate_cohort as cohort


def ledger(c1=1., c2=1., c=1., u=0., flex=.65, free=.5, b=1.):
    def titles(last, current, inv):
        held = .09375*last
        reserve = (.75*current+.25*last)/3.96
        return [held+reserve+inv, reserve+inv, .5*reserve+inv, inv]
    start = titles(c2, c1, b-sum([.09375*c2, (.75*c1+.25*c2)/3.96]))
    end = titles(c1, c, free)
    pick = .65625*c1+.3428125*c2-u
    dispatch = pick+flex
    q = dispatch+end[0]-.99*b
    return np.array([[*start, *end, b, dispatch, pick, flex, q, end[0], .01*b]])


def target(q, s):
    return np.array([.3, np.log(q), np.log(s), -.1])


class CohortTests(unittest.TestCase):
    def test_nonnegative_contract_alone_does_not_suffice(self):
        z = ledger(flex=.1, free=.8)
        y = target(.3, 1.)
        original = cohort.gate.intervals(z[:, 8], z[:, 9], y)
        self.assertTrue(original['feasible'][0])
        self.assertGreater(original['hi'][0]+z[0, 10], 0.)
        for arm in cohort.ARMS:
            r = cohort.bounds(z, y, arm, 'rights')
            self.assertFalse(r['feasible'][0])
            self.assertFalse(r['gate_ok'][0])
            if arm in ('A', 'S'):
                self.assertTrue(r['q_ok'][0] and r['stock_ok'][0])
                self.assertAlmostEqual(r['gate_floor'][0], .4365625)
            else:
                self.assertAlmostEqual(r['gate_floor'][0], .9990625)

    def test_orders_recovered_separately_and_each_arm_uses_its_rights(self):
        z = np.vstack([ledger(.8, 1.3, .9, .2), ledger(1.2, .7, 1.4, .4)])
        for arm in ('S', 'A'):
            for mode in cohort.MODES:
                out = cohort.bounds(z, target(1., .9), arm, mode)
                assert_allclose(out['c1'], [.8, 1.2])
                assert_allclose(out['c2'], [1.3, .7])
                assert_allclose(out['c'], [.9, 1.4])
                assert_allclose(out['exercise'], [.2, .4])
                assert_allclose(out['cap'], [.45, .675])
                assert_allclose(out['allowed'], [.45, .675] if mode == 'rights' else [.2, .4])
                if mode == 'booked':
                    assert_allclose(out['stock_floor'], z[:, 4]-z[:, 7])
                    assert_allclose(out['gate_floor'], z[:, 10])
        for arm in ('D', 'A0'):
            with self.assertRaises(ValueError):
                cohort.bounds(z, target(1., .9), arm, 'rights')

    def test_separate_production_and_reserve_failures(self):
        z = ledger()
        for arm in ('S', 'A'):
            free = cohort.bounds(z, target(.75, .5), arm, 'rights')
            frozen = cohort.bounds(z, target(.75, .5), arm, 'exercise')
            self.assertTrue(free['feasible'][0])
            self.assertTrue(frozen['gate_ok'][0] and frozen['stock_ok'][0])
            self.assertFalse(frozen['q_ok'][0] or frozen['feasible'][0])
        for arm in cohort.ARMS:
            y = target(1.1, .25)
            self.assertTrue(cohort.bounds(z, y, arm, 'exercise')['feasible'][0])
            frozen = cohort.bounds(z, y, arm, 'booked')
            self.assertTrue(frozen['gate_ok'][0] and frozen['q_ok'][0])
            self.assertFalse(frozen['stock_ok'][0] or frozen['feasible'][0])

    def test_open_and_closed_endpoints(self):
        # The upper stock band just reaches the signed reserve and held goods.
        c = (3.96*(.5-.09375)-.25)/.75
        z = ledger(c=c, free=0., flex=.95)
        y = target(1.4, .5)
        y[2] -= .01
        booked = cohort.bounds(z, y, 'D', 'booked')
        self.assertEqual(booked['stock_floor'][0], .5)
        self.assertTrue(booked['feasible'][0] and booked['upper_closed'][0])
        y[2] -= 1.e-8
        self.assertFalse(cohort.bounds(z, y, 'D', 'booked')['stock_ok'][0])
        # Equality at the production floor would set unassigned output to zero.
        y = target(.875, .5)
        y[1] -= .01
        q = cohort.bounds(ledger(c=(3.96*.125-.25)/.75), y, 'D', 'booked')
        self.assertEqual(q['q_floor'][0], .875)
        self.assertFalse(q['q_ok'][0] or q['feasible'][0])
        # Positive flexible intake excludes the bottom of this interval.
        g = cohort.bounds(ledger(), target(1.2, 1.19), 'D', 'rights')
        self.assertTrue(g['feasible'][0])
        self.assertEqual(g['gate_lo'][0], g['pick_min'][0])
        self.assertFalse(g['lower_closed'][0])

    def test_original_branch_fixed_and_nesting_across_modes(self):
        for arm in cohort.ARMS:
            z = ledger(u=.31 if arm in ('A', 'S') else 0.)
            original = z.copy()
            observed = target(z[0, 12], z[0, 13]/z[0, 8])
            for mode in cohort.MODES:
                self.assertTrue(cohort.bounds(z, observed, arm, mode)['fixed'][0])
            for y in (target(.7, .4), target(1., 1.), target(1.4, .3), observed):
                prev = cohort.gate.intervals(z[:, 8], z[:, 9], y)
                for mode in cohort.MODES:
                    result = cohort.bounds(z, y, arm, mode)
                    for key in ('feasible', 'fixed'):
                        self.assertFalse(result[key][0] and not prev[key][0])
                    if result['feasible'][0]:
                        self.assertGreaterEqual(result['lo'][0], prev['lo'][0]-1.e-14)
                        self.assertLessEqual(result['hi'][0], prev['hi'][0]+1.e-14)
                    prev = result
            assert_array_equal(original, z)

    def test_malformed_inputs_and_one_bad_account(self):
        z, y = ledger(), target(.8, .95)
        for col in range(15):
            bad = z.copy()
            bad[0, col] += .01
            with self.subTest(column=col), self.assertRaises(ValueError):
                cohort.bounds(bad, y, 'D', 'booked')
        for args in ((z[:, :-1], y, 'A', 'rights'), (z, y, 'S', 'missing'),
                     (z, y, 'X', 'rights'), (z, y[1:], 'D', 'rights'),
                     (ledger(u=.6), y, 'A', 'exercise'), (ledger(free=-.01), y, 'D', 'booked')):
            with self.assertRaises(ValueError):
                cohort.bounds(*args)

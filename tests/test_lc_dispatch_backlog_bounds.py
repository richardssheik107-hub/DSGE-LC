"""#732. Independent balance corners, cohort priority and physical constraints."""
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_backlog_bounds as b


def panel(stock=.5, free=.3):
    return {k: np.full((8, 2), v, dtype=float) for k, v in dict(
        q=1., physical=stock, prev_physical=stock, free=free,
        picked=.4, batch=.4, flex=.6-.01*stock).items()}


def levels(first, second, stock=500.):
    return b.prior.bounds.box((1000., .5, 1000., .5, stock, .5, first, .5),
                              (1000., .5, 1000., .5, first, .5, second, .5))


class BacklogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from scipy.optimize._highspy._core import _Highs
        except ImportError:
            return
        reset = getattr(_Highs, 'resetGlobalScheduler', None)
        if reset is not None:
            reset(True)
            cls.addClassCleanup(reset, True)

    def test_physical_corners_share_middle_inventory(self):
        obs = b.prior.bounds.box((1000., 5., 985., 10., 500., 2., 493., .5),
                                 (985., 10., 1020., 2., 493., .5, 505., 1.))
        _, lo, hi = obs
        corners = []
        for p, q, s0, s1, r, s2 in product(*zip(lo, hi, strict=True)):
            for first, second in product((-.01, .01), repeat=2):
                ds1 = (s1-s0+first*q)/p
                ds2 = (s2-s1+second*r)/p
                f1 = q/p-.4-.01*.5-ds1
                f2 = r/p-.4-.01*(.5+ds1)-ds2
                z = .595-f1
                total = z+.595-f2
                corners.append((z, total, total-.01*max(0., z)))
        raw = b.raw_ranges(panel(), obs)
        for j, name in enumerate(('z', 'total', 'net')):
            points = np.asarray(corners)[:, j]
            np.testing.assert_allclose(raw[name+'_low'], points.min(), atol=1.e-12)
            np.testing.assert_allclose(raw[name+'_high'], points.max(), atol=1.e-12)

    def test_first_over_delivery_is_not_negative_stock(self):
        # S1=.4 after shipping .1 extra. The second balance needs .101
        # buildup, since the first .1 already left and no longer shrinks.
        x, obs = panel(), levels(400., 501.)
        self.assertFalse(b.evaluate(x, obs, False, 'carry')[1].any())
        self.assertTrue(b.evaluate(x, obs, True, 'clear')[0].all())
        raw = b.raw_ranges(x, (obs[0],)*3)
        np.testing.assert_allclose(raw['total_low'], raw['net_low'])
        np.testing.assert_allclose(raw['total_high'], raw['net_high'])

    def test_pre_delivery_cap(self):
        # Free inventory is abundant, but the .7 first advance exceeds
        # the entire second .58 benchmark, even before any other pickup.
        x = panel(2., 1.8)
        self.assertFalse(b.evaluate(x, levels(1300., 2007., 2000.), True, 'carry')[1].any())

    def test_carry_old_shortfalls_can_be_distinct(self):
        x, obs = panel(), levels(900., 1200.)
        self.assertFalse(b.evaluate(x, obs, False, 'replace')[1].any())
        center, _, minimum = b.evaluate(x, obs, False, 'carry')
        self.assertTrue(center.all())
        np.testing.assert_allclose(minimum, .68)

    def test_reserved_stock_cannot_fund_a_new_shortfall(self):
        x = panel(free=.01)
        obs = b.prior.bounds.box((1000., .5, 1000., .5, 500., .5, 600., .5),
                                 (1000., .5, 900., .5, 600., .5, 600., .5))
        self.assertFalse(b.evaluate(x, obs, False, 'carry')[1].any())

    def test_shared_precision_can_change_joint_clearance(self):
        x, obs = panel(), levels(600., 521.)
        c, p, _ = b.evaluate(x, obs, False, 'clear')
        self.assertFalse(c.any())
        self.assertTrue(p.all())
        self.assertFalse(b.evaluate(x, levels(600., 525.), False, 'clear')[1].any())

    def test_no_terminal_advance_against_a_third_month(self):
        x, obs = panel(), levels(400., 300.)
        self.assertFalse(b.evaluate(x, obs, True, 'carry')[1].any())

    def test_full_makeup_reproduces_baseline(self):
        x = panel()
        for a, c in ((580., 480.), (590., 523.), (570., 515.), (400., 510.)):
            obs = levels(a, c)
            first, second, _ = b.evaluate(x, obs, False, 'clear')
            old = b.prior.bounds.screen(x, obs, True)
            for actual, expected in zip((first, second), old, strict=True):
                np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
    unittest.main()

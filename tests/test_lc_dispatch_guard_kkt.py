"""Seller stock floors on synthetic schedules only."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_guard_kkt as guard, live_floor_verify as old


def sample(rho=.5, qref=4., pref=2.):
    m = SimpleNamespace(guard_rho=rho, tau=.5, e=.25, late=.25, loss=.75,
                        qref=qref, pref=pref)
    x = np.zeros((4, 27))
    x[:, 5] = [4., 8., 2., 6.]
    x[:, 19] = 20.  # Current obligations deliberately differ from next due.
    c = np.array([4., 4., 10., 6.])
    due = np.array([4., 5., 8., 6.])
    reserve = due/3.
    # .5 of the unpaid lot is the seller's own, or .375 times due.
    # Before storage losses the floor therefore covers .5*rho times due.
    stock = .5*rho*due + np.array([0., .5, 2., 0.])
    return m, x, dict(c=c, due_next=due, inv=stock, client=.5*reserve,
                      earmarked=.5*reserve, physical=stock+reserve)


class SellerFloor(unittest.TestCase):
    def test_nested_projection_and_zero_restriction(self):
        for rho in (0., .25, .5):
            for qref, pref in ((4., 2.), (.3, 7.), (14., .125)):
                m, x, z = sample(rho, qref, pref)
                gap = np.array([1., 0., 0., 0.])
                norm, raw, errors, slack = guard.assess(m, x, z, gap)
                assert_array_equal(slack, [0., .5, 2., 0.])
                assert_array_equal(norm, np.zeros(4))
                assert_array_equal(raw, np.zeros(4))
                self.assertLess(max(errors.values()), 1.e-13)
                self.assertEqual(errors['stock'], old.validity(slack, gap))
                if rho:
                    self.assertGreater(old.validity(z['inv'], gap), 0.)
                else:
                    assert_array_equal(slack, z['inv'])

    def test_units_and_tie_on_the_price_branch(self):
        m, x, z = sample()
        gap = np.array([-.3, .25, .8, .2])
        norm, raw, errors, slack = guard.assess(m, x, z, gap)
        # Row 1: .5/4 == .25/2; raw returns .25, not the quantity .5.
        # Row 2: 2/4 > .8/2; raw returns .8.
        assert_array_equal(raw, [-.3, .25, .8, 0.])
        assert_array_equal(norm, np.minimum(slack/4., gap/2.))
        self.assertEqual(errors['stock'], old.validity(slack, gap))
        self.assertGreater(errors['stock'], 0.)
        self.assertEqual(errors['guard_projection'], 0.)
        # Row 2 of this example: raw quantity 2 is greater than .8,
        # but the normalized quantity 2/8 is smaller than .8/2.
        m.qref = 8.
        norm, raw, _, slack = guard.assess(m, x, z, gap)
        self.assertEqual(raw[2], 2.)
        self.assertNotEqual(raw[2], min(slack[2], gap[2]))

    def test_old_raw_is_not_always_a_price(self):
        m, x, z = sample(qref=1., pref=10.)
        gap = np.full(4, 100.)
        norm, raw, _, slack = guard.assess(m, x, z, gap)
        old_norm, old_raw = old.kkt(z['inv'], gap, m.qref, m.pref)
        assert_array_equal(norm, np.minimum(old_norm, slack/m.qref))
        assert_array_equal(raw, np.where(slack/m.qref < old_norm, slack, old_raw))
        wrong = np.where(slack/m.qref < old_raw/m.pref, slack, old_raw)
        self.assertNotEqual(wrong[1], raw[1])
        self.assertEqual(wrong[1], 1.75)
        self.assertEqual(raw[1], .5)

    def test_subtract_before_scaling_to_preserve_a_tie(self):
        m, x, z = sample(qref=3., pref=1.)
        x[:, 5] = 12.
        z.update(c=np.full(4, 12.), due_next=np.full(4, 12.), inv=np.full(4, 4.),
                 client=np.full(4, 2.), earmarked=np.full(4, 2.), physical=np.full(4, 8.))
        gap = np.full(4, 1./3.)
        norm, raw, errors, slack = guard.assess(m, x, z, gap)
        assert_array_equal(slack, np.ones(4))
        assert_array_equal(norm, gap)
        assert_array_equal(raw, gap)
        self.assertEqual(errors['guard_projection'], 0.)
        # Subtracting normalized stocks rounds the quantity below the tie.
        self.assertLess(4./3.-3./3., gap[0])
        self.assertNotEqual(slack[0], raw[0])

    def test_branch_selection_away_from_equilibrium(self):
        rng = np.random.default_rng(605)
        for rho in (0., .25, .5):
            m, x, z = sample(rho)
            for _ in range(15):
                m.qref, m.pref = np.exp(rng.uniform(-3., 3., 2))
                gap = rng.normal(size=4)
                stock = rng.uniform(-.5, 4., 4)
                state = dict(z, inv=stock, physical=stock+z['client']+z['earmarked'])
                norm, raw, errors, slack = guard.assess(m, x, state, gap)
                expected, units = old.kkt(slack, gap, m.qref, m.pref)
                assert_array_equal(norm, expected)
                assert_array_equal(raw, units)
                self.assertEqual(errors['stock'], old.validity(slack, gap))
                self.assertLess(errors['guard_projection'], 1.e-13)

    def test_order_timing_and_no_extra_physical_goods(self):
        m, x, z = sample()
        gap = np.array([1., 0., 0., 0.])
        # Tampering with the reported due amount must not relax the floor.
        altered = dict(z, due_next=z['due_next']*.8)
        _, _, errors, slack = guard.assess(m, x, altered, gap)
        self.assertGreater(errors['guard_schedule'], .1)
        assert_allclose(slack, [0., .5, 2., 0.])
        changed = dict(z, client=z['client']+.1, earmarked=z['earmarked']-.1)
        self.assertGreater(guard.assess(m, x, changed, gap)[2]['guard_prepaid'], .05)
        doubled = dict(z, physical=z['physical']+.25*z['due_next'])
        self.assertGreater(guard.assess(m, x, doubled, gap)[2]['guard_partition'], .5)
        short = dict(z, inv=z['inv']-.25, physical=z['physical']-.25)
        self.assertGreaterEqual(guard.assess(m, x, short, np.zeros(4))[2]['stock'], .25)

    def test_invalid_vectors_and_units(self):
        m, x, z = sample()
        for bad in (np.zeros((4, 1)), np.ones(4, dtype=complex), np.full(4, np.nan)):
            with self.assertRaises(ValueError):
                guard.assess(m, x, z, bad)
        for field, value in (('loss', 0.), ('guard_rho', 1.1), ('tau', -.01), ('e', 1.01),
                             ('qref', 0.), ('pref', np.inf)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                guard.assess(SimpleNamespace(**dict(vars(m), **{field: value})), x, z, np.zeros(4))

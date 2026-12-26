"""Synthetic #533 closure, state, and pricing tests without #532 witnesses."""

from contextlib import contextmanager
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_history_recheck as recheck


COVER = .7


def fixture(denom, mode="free"):
    survival, early_share, prior_due, root_q, anchor_q = .8, .2, 2.0, 2.0, 4.0
    end = COVER * (root_q if denom == "ratio" else anchor_q)
    protected = early_share * prior_due / survival
    free = end - protected
    root_bonds = np.array([[-8., 0., 0., 8.]])
    center = np.zeros(27)
    center[[5, 18, 19]] = [prior_due, .25, prior_due]
    opening = center.copy()
    opening[18] = (end - root_q + 1 + prior_due) / survival - protected
    old = opening.reshape(1, 27)
    future = np.zeros((8, 32))
    future[:, 0] = np.log([2.]*4 + [4.]*4)
    future[:, 4] = np.log([10.]*4 + [16.]*4)
    if mode == "near":
        plan, quote, h = 2.4, 12., np.array([-.25, 0., .25])
        future[4:, 8:10] = np.log(2.)
    else:
        plan, quote, h = 3., 13., np.zeros(3)
    v0 = np.zeros((1, 32))
    v0[0, 0] = np.log(root_q)
    root = dict(q=np.array([root_q]), inv=np.array([free]), physical=np.array([end]),
                earmarked=np.array([.3]), client=np.array([.2]),
                ds=np.array([1.]), due=np.array([prior_due]), c=np.array([prior_due]),
                physical_delivery=np.array([1+prior_due]), h=h[None, :], planned=np.array([plan]),
                forward=np.array([quote]), next_bonds=root_bonds, consumption=np.ones((1,4)))
    p = SimpleNamespace(inventory_survival=survival, beta=.96, gamma=[1., 2., 1., 0.],
                        shock_scales=np.array([.1, .2, .3, .4]))

    def transition(_, z):
        result = np.zeros((1, 16, 27))
        result[0, :, :4] = recheck.SHOCKS * p.shock_scales
        result[0, :, 4] = z["q"][0]
        result[0, :, 11:14] = z["next_bonds"][0, :3]
        result[0, :, 14:16] = z["h"][0, :2]
        result[0, :, 16:20] = [z["forward"][0], z["planned"][0], z["inv"][0], prior_due]
        return result

    def allocation(states, controls):
        if len(states) == 1:
            return root
        y = np.exp(controls[:, :24])
        spot, cons = y[:, 4], y[:, 7:11]
        wealth = -states[:, 11:14].sum(axis=1) - states[:, 14:16].sum(axis=1) * (spot - states[:, 16])
        bonds = np.zeros((len(states), 4))
        bonds[:, 3] = wealth - cons[:, 3]
        bonds[:, 0] = -bonds[:, 3]
        return dict(q=y[:, 0], spot=spot, consumption=cons, next_bonds=bonds, h=np.zeros((len(states), 3)),
                    collateral=np.full(len(states), .01), bond_price=np.ones(len(states)))

    m = SimpleNamespace(p=p, eps=recheck.SHOCKS.copy(), prob=np.full(16, 1/16), e=early_share, late=.3,
                        loss=survival, link=0, qref=anchor_q, c0=SimpleNamespace(q=anchor_q, spot=10.),
                        positive_anchor=np.ones(24), successors=transition)
    tree = SimpleNamespace(m=m, s=opening.copy(), extra=False, lam=1.0, closure="worker", mode=mode,
                           prob=np.full(8, 1/8), volume=.25, unit=10., allocation=allocation,
                           measure=lambda x, v: {"limit": 1e-12})
    x = [old, transition(old, root)[0, 1::2].copy()]
    v = [v0, future]
    for j in range(2, 6):
        x.append(np.broadcast_to(np.zeros(27), (8**j, 27)))
        v.append(np.broadcast_to(np.zeros(32), (8**j, 32)))
    return tree, x, v, center


@contextmanager
def original_parts(center):
    original = dict(failed={}, bad={}, branches=74896, raw=0., scaled=0., initial=0.)
    margins = [dict(month=j, n=8**j, over=0, nonpositive=0) for j in range(6)]
    with (
        patch.object(recheck.CHECK.timed, "center", return_value=center),
        patch.object(recheck.CHECK.timed, "transition", side_effect=lambda t, x, z: t.m.successors(x, z)),
        patch.object(recheck.book, "audit", return_value=original) as scan,
        patch.object(recheck.book.s.d, "margins", return_value=margins),
    ):
        yield scan


class DeliveryHistoryRecheck(unittest.TestCase):
    def test_each_denominator_reverses_opening_and_preserves_saved_inputs(self):
        for denom, expected in (("ratio", 2.), ("level", 4.)):
            t, x, v, center = fixture(denom)
            snapshot = t.s.copy()
            t.s.setflags(write=False)
            for a in x + v:
                a.setflags(write=False)
            with original_parts(center) as scan:
                r = recheck.verify(t, x, v, COVER, denom)
            self.assertTrue(r["passed"])
            self.assertEqual(r["stock"]["denominator"], expected)
            self.assertAlmostEqual(r["stock"]["achieved_cover"], COVER)
            self.assertAlmostEqual(r["stock"]["inferred_opening_free"], t.s[18])
            self.assertAlmostEqual(r["stock"]["target_implied_opening_free"], t.s[18])
            self.assertEqual(r["predecessor"]["successors"], 16)
            self.assertTrue(r["predecessor"]["check_493"]["applicable"])
            self.assertAlmostEqual(scan.call_args.args[3], r["stock"]["opening_cover"])
            np.testing.assert_array_equal(t.s, snapshot)
            json.dumps(r, allow_nan=False)

    def test_wrong_denominator_fails_target_without_reclassifying_opening(self):
        t, x, v, center = fixture("ratio")
        with original_parts(center) as scan:
            old = recheck.verify(t, x, v, COVER, "ratio")
            wrong = recheck.verify(t, x, v, COVER, "level")
        self.assertFalse(wrong["passed"])
        self.assertEqual(set(wrong["failed"]), {"target_stock", "target_normalized"})
        self.assertEqual(wrong["stock"]["opening_cover"], old["stock"]["opening_cover"])
        self.assertEqual(scan.call_args_list[0].args[3], scan.call_args_list[1].args[3])

    def test_near_position_uses_all_three_owners_and_full_cash_witness(self):
        t, x, v, center = fixture("ratio", "near")
        with original_parts(center):
            r = recheck.verify(t, x, v, COVER)
        self.assertTrue(r["passed"])
        np.testing.assert_allclose(r["predecessor"]["quote_gap"], [-.8, 0., 1.], atol=1e-13)
        self.assertLess(abs(r["predecessor"]["boxed_regret"]), 1e-12)
        self.assertTrue(r["predecessor"]["check_493"]["applicable"])

    def test_inherited_holdings_and_off_center_opening_fail(self):
        t, x, v, center = fixture("ratio")
        changed = [x[0].copy(), x[1].copy(), *x[2:]]
        changed[0][0, 15] += .03
        changed[1][4, 14] += .025
        t.s = changed[0][0].copy()
        with original_parts(center):
            r = recheck.verify(t, changed, v, COVER)
        self.assertFalse(r["passed"])
        self.assertTrue({"fixed_center", "successor_state", "inherited_choices"} <= r["failed"].keys())

    def test_493_diagnostic_is_optional_but_original_pricing_is_checked(self):
        t, x, v, center = fixture("ratio")
        with (
            original_parts(center),
            patch.object(recheck.predecessor, "necessary", side_effect=ValueError("fixture precondition")),
        ):
            r = recheck.verify(t, x, v, COVER)
            self.assertTrue(r["passed"])
            self.assertFalse(r["predecessor"]["check_493"]["applicable"])
            v[1][:, 4] += np.log(1.01)
            wrong = recheck.verify(t, x, v, COVER)
        self.assertFalse(wrong["passed"])
        self.assertIn("quote_raw", wrong["failed"])

    def test_rejects_missing_layer_and_wrong_innovation_kernel(self):
        t, x, v, center = fixture("ratio")
        with self.assertRaisesRegex(ValueError, "Five transitions"):
            recheck.verify(t, x[:-1], v, COVER)
        t.m.eps[[0, 1]] = t.m.eps[[1, 0]]
        with self.assertRaisesRegex(ValueError, "equal shock kernel"):
            recheck.verify(t, x, v, COVER)


if __name__ == "__main__":
    unittest.main()

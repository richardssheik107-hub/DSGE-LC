"""Synthetic acceptance checks for the #545 informed opening replay."""

from contextlib import ExitStack, contextmanager
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_informed_verify as informed


COVER = .7
RATIO = 1.37
K = 5


def fixture(miscarry=False):
    eps = np.array(list(product((-1., 1.), repeat=4)))
    signs = eps[1::2]
    scales = np.array([.02, .03, .01, .04])
    rho = np.array([.1, .25, .5, .75])
    center = np.zeros(27)
    center[[4, 5, 17, 18, 19]] = [3., .65, 3., .4, .65]
    model = SimpleNamespace(
        p=SimpleNamespace(inventory_survival=.8, shock_scales=scales, shock_persistence=rho),
        c0=SimpleNamespace(q=3., commitment=.65), eps=eps, ded=.94, usable=1., A=1.,
        tau=1., e=.25, loss=.8,
    )

    def allocation(state, policy):
        return {'planned': policy[:, 17]}

    def move(state, decision):
        children = np.repeat(state[:, None, :], 8, axis=1)
        children[:, :, :4] = state[:, None, :4] * rho
        children[:, :, 23] = children[:, :, 0]
        children[:, :, :3] += signs[None, :, :3] * scales[:3]
        if not miscarry:
            children[:, :, 17] = decision['planned'][:, None]
        return children

    solver = SimpleNamespace(m=model, center=center, s=center.copy(), lam=1., ns=27,
                             allocation=allocation, move=move,
                             measure=lambda x, v: {'limit': 0.})
    controls = [np.full((8**j, 32), 2. + .2 * j) for j in range(informed.H + 1)]
    return solver, controls


@contextmanager
def synthetic_audit(t, *, fail_negative=False, margin_failure=False):
    calls = []

    def independent_opening(t, cover, k):
        result = t.center.copy()
        result[:4] = t.m.eps[k] * t.m.p.shock_scales
        result[18] = t.m.c0.q * cover - t.m.e * result[19] / t.m.loss
        return result

    def parent(t, state, decision, children, choices, terminal):
        calls.append((t.s[3] > 0., len(state), terminal))
        if fail_negative and t.s[3] < 0.:
            return {'raw': 1., 'scaled': 1.}, {'room': 1.}
        return {'raw': 0., 'scaled': 0.}, {'room': 1.}

    def margins(t, x, v):
        return [dict(month=j, n=len(layer), nonpositive=0, over=int(margin_failure and j == 4))
                for j, layer in enumerate(x)]

    with ExitStack() as stack:
        stack.enter_context(patch.object(informed.signed, '_opening', independent_opening))
        stack.enter_context(patch.object(informed.ck.credit, 'controls', side_effect=lambda t, x, v:
                                        (t.allocation(x, v), {}, {'room': 1.})))
        stack.enter_context(patch.object(informed.ck.combined, 'leaf', return_value={}))
        stack.enter_context(patch.object(informed.ck, 'parent', parent))
        stack.enter_context(patch.object(informed.arrival.s.d, 'margins', margins))
        yield calls


def saved(t, controls, ratio=RATIO):
    original = t.s
    t.s = informed.root(t, COVER, K, ratio)
    try:
        return informed.arrival.b.states(t, controls)
    finally:
        t.s = original


class InformedOpeningTests(unittest.TestCase):
    def test_only_opening_plan_is_replaced_and_parent_plan_is_carried(self):
        t, v = fixture()
        original = t.s
        center = t.center.copy()
        for ratio in (.62, RATIO):
            expected = informed.arrival.root(t, COVER, K, 1.)
            difference = informed.root(t, COVER, K, ratio) - expected
            self.assertEqual(np.flatnonzero(difference).tolist(), [17])
            self.assertAlmostEqual(difference[17], t.m.c0.q * ratio - expected[17])
            x = saved(t, v, ratio)
            self.assertNotEqual(x[0][0, 17], x[1][0, 17])
            self.assertEqual(x[1][0, 17], v[0][0, 17])
            for layer in (*x, *v):
                layer.flags.writeable = False
            with synthetic_audit(t) as calls:
                result = informed.verify(t, x, v, COVER, K, ratio)
            self.assertEqual([r['sign'] for r in result], [K, K-1])
            self.assertEqual([r['passed'] for r in result], [True, True])
            for r in result:
                self.assertEqual(r['scan']['branches'], 9360)
                self.assertEqual(r['scan']['plan_inherited'], 0.)
                self.assertEqual([m['n'] for m in r['margins']], [1, 8, 64, 512, 4096])
            for positive in (True, False):
                self.assertEqual(sum(n for sign, n, _ in calls if sign == positive), 585)
                self.assertEqual(sum(n for sign, n, end in calls if sign == positive and end), 512)
            self.assertIs(t.s, original)
            np.testing.assert_array_equal(t.center, center)

    def test_negative_original_equation_and_terminal_margin_each_gate(self):
        t, v = fixture()
        x = saved(t, v)
        with synthetic_audit(t, fail_negative=True):
            result = informed.verify(t, x, v, COVER, K, RATIO)
        self.assertEqual([r['passed'] for r in result], [True, False])
        self.assertIn('raw', result[1]['scan']['failed'])
        with synthetic_audit(t, margin_failure=True):
            result = informed.verify(t, x, v, COVER, K, RATIO)
        self.assertEqual([r['passed'] for r in result], [False, False])

    def test_replay_consistency_does_not_excuse_wrong_plan_inheritance(self):
        t, v = fixture(miscarry=True)
        x = saved(t, v)
        with synthetic_audit(t):
            result = informed.verify(t, x, v, COVER, K, RATIO)
        for r in result:
            self.assertFalse(r['passed'])
            self.assertGreater(r['scan']['plan_inherited'], informed.ck.threshold('transition'))
            self.assertIn('transition', r['scan']['failed'])

    def test_malformed_inputs_and_wrong_saved_ratio_fail_closed(self):
        t, v = fixture()
        x = saved(t, v)
        original = t.s
        for bad in (0., -1., np.inf, np.nan, True):
            with self.subTest(ratio=bad), self.assertRaises(ValueError):
                informed.verify(t, x, v, COVER, K, bad)
        with self.assertRaises(ValueError):
            informed.verify(t, x, v, COVER, K-1, RATIO)
        with self.assertRaises(ValueError):
            informed.verify(t, x[:-1], v, COVER, K, RATIO)
        with self.assertRaises(AssertionError):
            informed.verify(t, x, v, COVER, K, RATIO + .05)
        self.assertIs(t.s, original)


if __name__ == '__main__':
    unittest.main()

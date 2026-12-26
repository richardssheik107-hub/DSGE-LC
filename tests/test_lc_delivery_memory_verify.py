"""Synthetic clock and acceptance tests for bounded opening histories."""

from contextlib import ExitStack, contextmanager
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_memory_verify as memory


COVER, RATIO, K = .7, 1.37, 5


def fixture(now=.5):
    eps = np.asarray(list(product((-1., 1.), repeat=4)))
    primitive = np.array([.04, .03, .01, .04])
    scales = primitive * np.array([now, 1., 1., 1.])
    rho = np.array([.5, .25, .5, .75])
    center = np.zeros(27)
    center[[4, 5, 17, 18, 19]] = [3., .65, 3., .4, .65]
    model = SimpleNamespace(
        p=SimpleNamespace(inventory_survival=.8, shock_scales=scales, shock_persistence=rho),
        c0=SimpleNamespace(q=3., commitment=.65), eps=eps, ded=.94, usable=1., A=1.,
        tau=1., e=.25, loss=.8, now=now, later=1.-now, end=0., primitive=primitive,
    )

    def allocation(state, policy):
        return {'planned': policy[:, 17]}

    def move(state, decision):
        children = np.repeat(state[:, None, :], 8, axis=1)
        carried = rho[0] * state[:, 0] + model.later * (state[:, 0] - state[:, 23]) / now
        children[:, :, 23] = carried[:, None]
        children[:, :, 0] = carried[:, None] + eps[1::2, 0] * scales[0]
        children[:, :, 1:3] = state[:, None, 1:3] * rho[1:3] + eps[1::2, 1:3] * scales[1:3]
        children[:, :, 3] = state[:, 3, None] * rho[3] + scales[3]
        children[:, :, 17] = decision['planned'][:, None]
        return children

    t = SimpleNamespace(m=model, center=center, s=center.copy(), lam=1., ns=27,
                        allocation=allocation, move=move, measure=lambda x, v: {'limit': 0.})
    v = [np.full((8**j, 32), 2. + .2 * j) for j in range(memory.H + 1)]
    return t, v


def states(t, v, root):
    original = t.s
    try:
        t.s = root
        return memory.arrival.b.states(t, v)
    finally:
        t.s = original


@contextmanager
def checks(t, *, fail_negative=False):
    def opening(context, cover, k):
        result = context.center.copy()
        result[:4] = context.m.eps[k] * context.m.p.shock_scales
        result[18] = context.m.c0.q * cover - context.m.e * result[19] / context.m.loss
        return result

    def parent(t, state, decision, children, choices, terminal):
        raw = float(fail_negative and t.s[3] < 0.)
        return dict(raw=raw, scaled=0.), {'room': 1.}

    def margins(t, x, v):
        return [dict(month=j, n=len(layer), nonpositive=0, over=0) for j, layer in enumerate(x)]

    with ExitStack() as stack:
        stack.enter_context(patch.object(memory.informed.signed, '_opening', opening))
        stack.enter_context(patch.object(memory.ck.timed, 'center', side_effect=lambda t: t.center.copy()))
        stack.enter_context(patch.object(memory.ck.credit, 'controls',
                                        side_effect=lambda t, x, v: (t.allocation(x, v), {}, {'room': 1.})))
        stack.enter_context(patch.object(memory.ck.combined, 'leaf', return_value={}))
        stack.enter_context(patch.object(memory.ck, 'parent', parent))
        stack.enter_context(patch.object(memory.arrival.s.d, 'margins', margins))
        yield


class MemoryVerifyTests(unittest.TestCase):
    def test_exact_radii_for_front_and_half_against_infinite_history_series(self):
        for now in (.5, 1.):
            with self.subTest(now=now):
                t, _ = fixture(now)
                demand, material = t.m.primitive[:2]
                rho, rho_m = t.m.p.shock_persistence[:2]
                terms = np.arange(80)
                expected = [demand * np.sum(now * rho**(terms+1) + (1.-now) * rho**terms),
                            material * np.sum(rho_m**(terms+1))]
                np.testing.assert_allclose(memory.bounds(t), expected, rtol=0., atol=1e-16)

    def test_zero_history_exactly_matches_informed_verifier(self):
        t, v = fixture()
        informed = memory.informed.root(t, COVER, K, RATIO)
        zero = memory.root(t, COVER, K, RATIO, [0., 0.])
        np.testing.assert_array_equal(zero, informed)
        x = states(t, v, informed)
        with checks(t):
            self.assertEqual(memory.verify(t, x, v, COVER, K, RATIO, [0., 0.]),
                             memory.informed.verify(t, x, v, COVER, K, RATIO))

    def test_closed_box_root_keeps_innovation_and_both_collateral_signs(self):
        t, v = fixture()
        original = t.s
        base = memory.informed.root(t, COVER, K, RATIO)
        delta = memory.bounds(t) * [1., -1.]
        moved = memory.root(t, COVER, K, RATIO, delta)
        self.assertEqual(np.flatnonzero(moved - base).tolist(), [0, 1, 23])
        self.assertAlmostEqual(moved[0] - moved[23], base[0])
        self.assertAlmostEqual(moved[1] - delta[1], base[1])
        rho, rho_m = t.m.p.shock_persistence[:2]
        x = states(t, v, moved)
        for j, (shifted, prior) in enumerate(zip(x, states(t, v, base), strict=True)):
            np.testing.assert_allclose(shifted[:, [0, 23]] - prior[:, [0, 23]], delta[0] * rho**j, atol=1e-15)
            np.testing.assert_allclose(shifted[:, 1] - prior[:, 1], delta[1] * rho_m**j, atol=1e-15)
        for layer in (*x, *v):
            layer.flags.writeable = False
        with checks(t):
            reports = memory.verify(t, x, v, COVER, K, RATIO, delta)
        self.assertEqual([r['sign'] for r in reports], [K, K-1])
        self.assertEqual([r['scan']['branches'] for r in reports], [9360, 9360])
        self.assertTrue(all(r['passed'] for r in reports))
        with checks(t, fail_negative=True):
            reports = memory.verify(t, x, v, COVER, K, RATIO, delta)
        self.assertEqual([r['passed'] for r in reports], [True, False])
        self.assertIn('raw', reports[1]['scan']['failed'])
        self.assertIs(t.s, original)

    def test_independent_opening_gate_rejects_replayed_wrong_inherited_position(self):
        t, v = fixture()
        shift = memory.bounds(t) / 2.
        original_root = memory.root

        def wrong_root(*args):
            candidate = original_root(*args)
            candidate[15] += .01
            return candidate

        x = states(t, v, wrong_root(t, COVER, K, RATIO, shift))
        with checks(t), patch.object(memory, 'root', wrong_root):
            reports = memory.verify(t, x, v, COVER, K, RATIO, shift)
        self.assertTrue(all(not r['passed'] and 'initial' in r['scan']['failed'] for r in reports))

    def test_invalid_bound_clock_or_shift_fails_closed(self):
        t, v = fixture()
        upper = np.nextafter(memory.bounds(t)[0], np.inf)
        x = states(t, v, memory.root(t, COVER, K, RATIO, [0., 0.]))
        original = t.s
        for value in ([upper, 0.], [0., np.inf], [0.], [0., 1j], [False, True]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                memory.verify(t, x, v, COVER, K, RATIO, value)
        with self.assertRaises(ValueError):
            memory.verify(t, x, v, COVER, K-1, RATIO, [0., 0.])
        t.m.end = .1
        with self.assertRaises(ValueError):
            memory.bounds(t)
        t.m.end = 0.
        t.m.p.shock_persistence[0] = 1.
        with self.assertRaises(ValueError):
            memory.bounds(t)
        self.assertIs(t.s, original)


if __name__ == '__main__':
    unittest.main()

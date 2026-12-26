"""Synthetic tests of complete plan-update forests and inherited collateral histories."""

from contextlib import ExitStack, contextmanager
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_update_verify as update


RHO, SIGMA, RATIO = .75, .04, 1.32


def fixture(j):
    eps = np.array(list(product((-1., 1.), repeat=4)))
    scales = np.array([.01, .02, .03, SIGMA])
    persistence = np.array([.2, .25, .5, RHO])
    m = SimpleNamespace(eps=eps, p=SimpleNamespace(shock_scales=scales, shock_persistence=persistence),
                        c0=SimpleNamespace(q=3.), e=.25, loss=.8)
    center = np.zeros(27)
    center[[4, 5, 17, 18, 19]] = [3., .6, 3., 1.9, .6]
    opening = center.copy()
    opening[:4] = eps[5] * scales

    def allocation(state, policy):
        return {'planned': policy[:, 17], 'q': policy[:, 4]}

    def successors(state, decisions):
        full = np.repeat(state[:, None, :], 16, axis=1)
        full[:, :, :4] *= persistence
        full[:, :, 23] = full[:, :, 0]
        full[:, :, :4] += eps * scales
        full[:, :, 4] = decisions['q'][:, None]
        full[:, :, 17] = decisions['planned'][:, None]
        return full

    m.successors = successors
    t = SimpleNamespace(m=m, center=center, s=opening.copy(), allocation=allocation,
                        measure=lambda X, V: {'limit': 0.})

    def tree(first, controls):
        states = [first.copy()]
        for u in controls[:-1]:
            last = states[-1]
            states.append(successors(last, allocation(last, u))[:, 1::2].reshape(-1, 27))
        return states

    v = [np.ones((8**k, 32)) for k in range(update.H + 1)]
    for k, controls in enumerate(v):
        controls[:, 4] = 4. + .1 * (np.arange(8**k) % 8)
        controls[:, 17] = 2. + k
    x = tree(opening[None], v)
    V = [u.copy() for u in v[j:]]
    V[0][:, 17] += .25
    first = x[j].copy()
    first[:, 17] = RATIO * first[:, 4]
    return t, x, v, tree(first, V), V


@contextmanager
def checks(t, *, fail_earlier_low=False, fail_terminal=False):
    audited = []
    leaf_counts = []

    def opening(context, cover, k):
        expected = context.center.copy()
        expected[:4] = context.m.eps[k] * context.m.p.shock_scales
        expected[18] = cover * context.m.c0.q - context.m.e * expected[19] / context.m.loss
        return expected

    def parent(t, state, decisions, kept, choices, terminal):
        full = t.m.successors(state, decisions)
        audited.extend(zip(state[:, 17].tolist(), state[:, 3].tolist(), strict=True))
        peak = update.ck.peak(full[:, 1::2].reshape(-1, 27) - kept)
        if terminal:
            leaf_counts.append(len(state) * 16)
        # This cutoff can only be hit by a low inherited history, even if the
        # current negative sign is checked on the all-high older history.
        raw = 1. if fail_earlier_low and np.min(state[:, 3]) < -.07 else 0.
        return dict(raw=raw, scaled=0., transition=peak,
                    leaf_raw=float(fail_terminal and terminal)), {'collateral': 1.}

    def margins(t, X, V):
        return [dict(month=k, n=len(rows), nonpositive=0, over=0) for k, rows in enumerate(X)]

    with ExitStack() as stack:
        stack.enter_context(patch.object(update.signed, '_opening', opening))
        stack.enter_context(patch.object(update.ck.timed, 'transition',
                                        side_effect=lambda t, state, z: t.m.successors(state, z)))
        stack.enter_context(patch.object(update.ck.credit, 'controls',
                                        side_effect=lambda t, x, v: (t.allocation(x, v), {}, {'strict': 1.})))
        stack.enter_context(patch.object(update.ck, 'parent', parent))
        stack.enter_context(patch.object(update.arrival.s.d, 'margins', margins))
        yield audited, leaf_counts


class PlanUpdateVerifyTests(unittest.TestCase):
    def test_both_cut_points_and_every_inherited_collateral_history(self):
        for j, representative, all_branches in ((1, 9344, 139776), (2, 9216, 139264)):
            with self.subTest(j=j):
                t, x, v, X, V = fixture(j)
                original = t.s
                self.assertTrue(np.all(X[0][:, 17] == RATIO * x[j][:, 4]))
                self.assertTrue(np.all(X[1][:, 17] != X[0][0, 17]))
                for rows in (*x, *v, *X, *V):
                    rows.flags.writeable = False
                with checks(t) as (audited, leaves):
                    result = update.verify(t, x, v, X, V, j, RATIO)
                self.assertTrue(result['passed'])
                scan = result['scan']
                self.assertEqual(scan['branches'], representative)
                self.assertEqual(scan['full_branches'], all_branches)
                self.assertEqual(scan['opening_histories'], 2 * 16**j)
                self.assertEqual(sum(leaves), 2 * 16**update.H)
                target = np.array([entry[1] for entry in audited[:scan['opening_histories']]])
                independent = [SIGMA * sum(s * RHO**k for k, s in enumerate(signs))
                               for signs in product((-1., 1.), repeat=j+1)]
                np.testing.assert_allclose(np.sort(target), np.sort(np.tile(independent, 8**j)), atol=1e-15)
                self.assertIs(t.s, original)

    def test_rejects_changed_opening_and_wrong_inherited_source(self):
        t, x, v, X, V = fixture(2)
        X[0][40, 15] += .001
        with checks(t):
            result = update.verify(t, x, v, X, V, 2, RATIO)
        self.assertFalse(result['passed'])
        self.assertIn('initial', result['scan']['failed'])
        t, x, v, X, V = fixture(2)
        v[0][0, 17] += .001
        with checks(t):
            result = update.verify(t, x, v, X, V, 2, RATIO)
        self.assertFalse(result['passed'])
        self.assertIn('initial', result['scan']['failed'])

    def test_lower_inherited_history_and_terminal_failures_each_gate(self):
        t, x, v, X, V = fixture(2)
        with checks(t, fail_earlier_low=True):
            result = update.verify(t, x, v, X, V, 2, RATIO)
        self.assertFalse(result['passed'])
        self.assertIn('raw', result['scan']['failed'])
        with checks(t, fail_terminal=True):
            result = update.verify(t, x, v, X, V, 2, RATIO)
        self.assertFalse(result['passed'])
        self.assertIn('leaf_raw', result['scan']['failed'])

    def test_rejects_malformed_cut_ratio_or_forest(self):
        t, x, v, X, V = fixture(1)
        for j, ratio in ((True, RATIO), (0, RATIO), (3, RATIO), (1, 0.), (1, np.nan)):
            with self.subTest(j=j, ratio=ratio), self.assertRaises(ValueError):
                update.verify(t, x, v, X, V, j, ratio)
        with self.assertRaises(ValueError):
            update.verify(t, x, v, X[:-1], V, 1, RATIO)


if __name__ == '__main__':
    unittest.main()

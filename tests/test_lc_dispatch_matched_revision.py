"""#1010. Check conditional arithmetic means, shared marks and frozen aggregates."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_matched_revision as r


class MatchedRevision(unittest.TestCase):
    def setUp(self):
        self.prices = [np.array([2.]), np.array([1., 3.]), np.array([1., 3., 2., 6.])]
        self.sdf = [np.array([[1., 3.]]), np.array([[3., 1.], [1., 3.]])]

    def test_local_normalization_and_physical_mean(self):
        a, b, w = r.forecasts(self.prices, self.sdf)
        r.same(a[0, 2], [3.])
        r.same(b[1, 2], [1.5, 5.])
        r.same(b[0, 2], [4.125])
        changed = [self.sdf[0]*2., self.sdf[1]*np.array([[4.], [.2]])]
        _, repriced, _ = r.forecasts(self.prices, changed)
        r.same(b[0, 2], repriced[0, 2])
        terms = r.components(a[0, 2], a[1, 2], b[0, 2], b[1, 2], w[0])
        r.same(terms[:, 0], terms[:, 1:].sum(1))
        r.same(np.exp(terms[:, 1]), [2./3., 4./3.])
        r.same(terms[:, 2], np.full(2, np.log(3.25/4.125)))

    def test_no_tilt(self):
        a, b, w = r.forecasts(self.prices, [np.ones_like(x) for x in self.sdf])
        terms = r.components(a[0, 2], a[1, 2], b[0, 2], b[1, 2], w[0])
        r.same(terms[:, 2:], np.zeros((2, 2)))

    def test_reordered_exit_and_bad_kernels(self):
        a, b, w = r.forecasts(self.prices, self.sdf)
        with self.assertRaises(ValueError):
            r.components(a[0, 2], a[1, 2], b[0, 2], b[1, 2][::-1], w[0])
        self.sdf[0][0, 0] = 0.
        with self.assertRaises(ValueError):
            r.forecasts(self.prices, self.sdf)

    def test_same_february_price_cancels(self):
        e = np.array([[.04, .04, -.04, -.04]])
        z = r.restriction(e)
        self.assertEqual(z['temporary']['positive'], 1)
        self.assertEqual(r.restriction(-e)['temporary']['negative'], 1)
        e[0, 2] += .035
        z = r.restriction(e)
        self.assertAlmostEqual(z['up'], .015)
        self.assertEqual(z['april'], 0)
        self.assertAlmostEqual(r.restriction(-e)['down'], .015)

    def test_terminal_leg_is_separate(self):
        z = r.restriction(np.array([[.03, .03, -.03, .02]]))
        self.assertEqual(z['april'], 1)
        self.assertEqual(z['without_terminal']['hits'], 1)
        self.assertEqual(z['temporary']['hits'], 0)
        with self.assertRaises(ValueError):
            r.restriction(np.zeros((0, 4)))

    def test_missing_collateral_sign(self):
        block = dict(financial=True, books=[dict(collateral_sign=1)]*2)
        with self.assertRaises(ValueError):
            r.eligibility(block, 1, {}, [])

    def test_aggregate_and_rejected_changes(self):
        record = r.read(r.PUBLIC)
        self.assertTrue(r.verify(record))
        cases = record['arms']
        self.assertEqual([cases[d]['six_directions']['count'] for d in r.ARMS], [4, 8, 0, 0])
        for key in r.MARKS:
            self.assertEqual(cases['original']['six_directions'][key]['raise_net'], 4)
        self.assertEqual(cases['dual']['six_directions']['settle']['april'], 4)
        bad = deepcopy(record)
        bad['arms']['original']['six_directions']['close']['raise_net'] = 0
        with self.assertRaises(ValueError):
            r.verify(bad)
        bad['arms']['original']['six_directions']['close']['april'] = 5
        bad['summary'] = r.RUN.canonical(bad['arms'])
        with self.assertRaises(ValueError):
            r.verify(bad)


    def test_no_market_magnitudes_even_after_rehashing(self):
        doc = r.read(r.PUBLIC)
        for path, value in [(('all', 'close', 'min_change'), .1),
                            (('six_directions', 'settle', 'up'), .2),
                            (('all', 'abs_revision'), .12345678),
                            (('price_directions', 'abs_revision'), .01),
                            (('all', 'settle', 'temporary', 'price'), .3)]:
            old = deepcopy(doc)
            d = old['arms']['original']
            for k in path[:-1]:
                d = d[k]
            d[path[-1]] = value
            old['summary'] = r.RUN.canonical(old['arms'])
            with self.assertRaises(ValueError):
                r.verify(old)

    def test_suppression_preserves_only_sign_counts(self):
        def release(x):
            private = r.restriction(np.array([[x, x, x, x]]))
            cell = dict(count=1, close=private, settle=private, **{f: .0111111 for f in r.MODEL})
            return r.publication({a: {g: cell for g in r.GROUPS} for a in r.ARMS})
        first = release(.05)
        self.assertEqual(first, release(.08))
        self.assertEqual(first['original']['all']['abs_revision'], .0111)
        self.assertNotIn('abs_revision', first['original']['six_directions'])
        self.assertNotIn('up', first['original']['all']['close'])


if __name__ == '__main__':
    unittest.main()

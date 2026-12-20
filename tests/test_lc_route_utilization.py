"""Portable tests of the 65d bounds. No survey observations or licensed private files."""
import itertools
import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import route_utilization as ru


def corners(a, b):
    for choice in itertools.product([False, True], repeat=a.size):
        yield np.where(np.array(choice).reshape(a.shape), a, b)


class IntervalTests(unittest.TestCase):
    def test_log_mean_exact_split_with_equal_months(self):
        x = np.array([[11, 5, 9], [9, 7, 9], [9, 8, 8], [13, 8, 11]], float)
        q, shares = ru.rc.split(x)
        w = ru.means(x)/ru.means(x.sum(1))[:, None]
        np.testing.assert_allclose(w*np.diff(np.log(x), axis=0), shares, atol=1.e-13)
        np.testing.assert_allclose(shares.sum(1), q, atol=1.e-13)
        self.assertEqual(ru.means(x)[0, 2], 9)
        with self.assertRaises(ValueError):
            ru.means([2, 0, 1])

    def test_shared_endpoints_and_uncertain_weights(self):
        p = np.array([1., 8., 3., 4.])
        keep = np.array([True, False, True, True])
        v = ru.projection(p, keep)
        self.assertEqual(v[1], 0)
        a = np.arange(5.)[:, None]
        b = a+.4
        w = np.array([.2, .4, .3, .2])[:, None]
        error = np.full_like(w, .03)
        exact = ru.support(v, a, b, w, error*0)[0]
        fixed, uncertain = [], []
        for x in corners(a, b):
            dx = np.diff(x[:, 0])
            fixed.append(v @ (w[:, 0]*dx))
            for u in corners(w-error, w+error):
                uncertain.append(v @ (u[:, 0]*dx))
        np.testing.assert_allclose(exact, [min(fixed), max(fixed)], atol=1.e-14)
        low, high = ru.support(v, a, b, w, error)[0]
        self.assertLessEqual(low, min(uncertain)+1.e-14)
        self.assertGreaterEqual(high, max(uncertain)-1.e-14)
        # Adjacent same-sign slopes cannot both exploit their shared endpoint fully.
        naive_width = 2*.4*sum(abs(v*w[:, 0]))
        self.assertLess(exact[1]-exact[0], naive_width)
        with self.assertRaises(ValueError):
            ru.projection(p, np.arange(4))

    def test_growth_scale(self):
        a = np.array([1., 1.4, 1.2, 2.1, 1.6])
        b = a+np.linspace(.02, .1, len(a))
        keep = np.arange(4) != 1
        low, high = ru.norm_box(keep, a, b)
        for x in corners(a, b):
            q = np.diff(x)[keep]
            self.assertTrue(low <= np.linalg.norm(q-q.mean()) <= high)
        with self.assertRaises(ValueError):
            ru.norm_box(keep, a-4, b+4)

    def test_composition_respects_common_total(self):
        lo = np.array([[5., 1., 6.], [3., 4., 7.], [7., 3., 4.]])
        hi = lo+.8
        v = ru.projection([-2., 3.], np.ones(2, bool))
        w = np.array([[.5, .3, .2, 1.], [.4, .4, .2, 1.]])
        err = np.array([[.001, .005, .002, 0.], [.002, .004, .001, 0.]])
        a, b = np.log(ru.joined(lo)), np.log(ru.joined(hi))
        low, high = ru.mixture_support(v, a, b, w, err)
        for x in corners(lo, hi):
            dx = np.diff(np.log(ru.joined(x)), axis=0)
            val = v @ (w*dx)
            delta = val[:-1].sum()-val[-1]
            margin = np.sum(abs(v[:, None]*dx)*err)
            self.assertTrue(low-1.e-12 <= delta-margin <= delta+margin <= high+1.e-12)
        with self.assertRaises(ValueError):
            ru.mixture_support(v, a, b, w, err+.01)

    def test_simultaneous_capacity_and_route_endpoints(self):
        a = np.array([[4., 3., 5.], [3., 6., 4.], [8., 6., 5.], [6., 8., 4.]])
        b = a+[2., 2., 3.]
        low, high = a.sum(1)+.5, a.sum(1)+1.
        x, y = ru.fixed_endpoints(np.stack([a, b], axis=2), np.log(low), np.log(high))
        np.testing.assert_allclose(np.exp(x)[:, :-1], a)
        np.testing.assert_allclose(np.exp(y)[:, :-1], a+1.)
        # Three upper endpoints cannot be imposed together with the common upper sum.
        self.assertTrue(np.all(np.exp(y)[:, :-1].sum(1) > high))
        q = ru.joined(a/2)
        keep = np.ones(len(a)-1, bool)
        v = ru.projection([2., 1., 3.], keep)
        limits = ru.capacity_examples(v, q, (x, y), keep)
        z = np.diff(np.log(q[:, -1]))
        w = ru.means(q)/ru.means(q[:, -1])[:, None]
        for j in range(4):
            values = [v @ (w[:, j]*np.diff(k))/np.linalg.norm(z-z.mean())
                      for k in corners(x[:, j], y[:, j])]
            np.testing.assert_allclose(limits[j], [min(values), max(values)], atol=1.e-12)
        with self.assertRaises(ValueError):
            ru.fixed_endpoints(np.stack([a, b], axis=2), np.log(low-3), np.log(low-2))

    def test_singleton_and_uncertain_quantities(self):
        raw = np.array([[10., 8., 6.], [9., 8., 7.], [14., 8., 9.], [13., 9., 8.], [12., 8., 6.]])
        cap = np.array([[24., 17., 25.], [23., 17., 25.], [22., 22., 27.],
                        [25., 21., 20.], [26., 18., 17.]])
        p = np.array([.4, -.1, .3, -.2])
        fixed = ru.joined(raw)
        c = ru.joined(cap)
        levels = np.log([fixed, c, fixed/c])
        w = ru.means(fixed)/ru.means(fixed[:, -1])[:, None]
        actual = w*np.diff(levels, axis=1)
        for keep in (np.ones(4, bool), np.arange(4) != 2):
            exact, mix, witness, gap, _ = ru.decompose(
                (raw, levels, levels, w, w*0, actual), p, keep)
            np.testing.assert_allclose(exact.mean(2), witness, atol=1.e-11)
            np.testing.assert_allclose(mix, gap, atol=2.e-10)
            self.assertGreater(abs(gap), .0001)
            lo, hi = ru.joined(raw-.1), ru.joined(raw+.1)
            lower = np.log([lo, c-.3, lo/(c+.3)])
            upper = np.log([hi, c+.3, hi/(c-.3)])
            error = np.maximum(abs(ru.means(lo)/ru.means(hi[:, -1])[:, None]-w),
                               abs(ru.means(hi)/ru.means(lo[:, -1])[:, None]-w))
            error[:, -1] = 0
            outer, mix, *_ = ru.decompose((raw, lower, upper, w, error, actual), p, keep)
            rng = np.random.default_rng(651)
            for _ in range(80):
                q = ru.joined(raw+rng.uniform(-.1, .1, raw.shape))
                k = ru.joined(cap+rng.uniform(-.1, .1, raw.shape))
                dx = np.diff(np.log([q, k, q/k]), axis=1)
                z = dx[0, keep, -1]
                u = ru.means(q)/ru.means(q[:, -1])[:, None]
                values = ru.projection(p, keep) @ (u*dx)/np.linalg.norm(z-z.mean())
                self.assertTrue(np.all((outer[..., 0] <= values) & (values <= outer[..., 1])))
                self.assertTrue(mix[0] <= values[1, :-1].sum()-values[1, -1] <= mix[1])


class PublicTests(unittest.TestCase):
    def test_archive(self):
        record = ru.validate(ru.read(ru.OUT))
        self.assertEqual(len(record['local_sha256']['bounds.csv']), 64)
        for grid in record['cases'].values():
            for rule in grid.values():
                for clock in rule.values():
                    for scope in ('full', 'leave'):
                        mica = clock[scope]['mica']
                        self.assertGreater(mica['utilization'][0], max(map(abs, mica['capacity'])))
        main = record['cases']['3px_0.12pt']['average']['now']
        a, b = main['fixed_capacity_examples']['mica']
        self.assertLess(a, 0)
        self.assertGreater(b, 0)
        self.assertAlmostEqual(main['full']['mica']['utilization'][0], .27559129, places=7)

    def test_previous_printed_totals_and_omissions(self):
        prior = ru.rc.validate(ru.read(ru.rc.OUT))['cases']
        for grid in ru.read(ru.OUT)['cases'].values():
            for name, quotes in grid.items():
                for clock, record in quotes.items():
                    for route in ru.ROUTES:
                        for scope in ('full', 'leave'):
                            p = prior[name][scope]['monthly'][clock][route]
                            a, b = (p, p) if scope == 'full' else (p['low'], p['high'])
                            low, high = record[scope][route]['quantity']
                            self.assertTrue(low <= a <= b <= high)

    def test_tampering(self):
        record = ru.read(ru.OUT)
        for field in ('coverage', 'witness', 'composition'):
            item = deepcopy(record)
            block = item['cases']['5px_0.50pt']['last']['lag']
            if field == 'coverage':
                del block['leave']['salt']
            elif field == 'witness':
                block['fixed_capacity_examples']['mica'] = [1., 2.]
            else:
                block['full']['composition'] = [-3., -1.]
            with self.assertRaises(ValueError):
                ru.validate(item)


if __name__ == '__main__':
    unittest.main()

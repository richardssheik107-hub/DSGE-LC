"""Verify both stock bounds against literal ownership shares and additive stock offsets."""
import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import stock_offset as off
from scripts.lc_evidence.record import read


def correlations(prices, inventory):
    """Full and all original growth-row omissions via within-path pair differences."""
    p = np.diff(np.log(prices), axis=1)
    s = np.diff(np.log(inventory), axis=1)
    vals = []
    for j in range(-1, p.shape[1]):
        ix = np.flatnonzero(np.arange(p.shape[1]) != j)
        a, b = np.triu_indices(len(ix), 1)
        u = (p[:, ix[a]]-p[:, ix[b]]).ravel()
        v = (s[:, ix[a]]-s[:, ix[b]]).ravel()
        vals.append((u @ v)/np.sqrt((u @ u)*(v @ v)))
    return np.asarray(vals)


def direct_family(p, inv, physical):
    """Common mixing factors and common offsets in original units, not the grid coordinates."""
    i, f = ((x.max()+x.min())/2 for x in [inv, physical])
    # Map selected grid boundaries and interiors back to actual ownership ratios.
    shares = [0., .001, .125, .37, .5, .87, .999, 1.]
    shares += [r*i/((1-r)*f+r*i) for r in (1/128, 1/16, .5, 15/16, 127/128)]
    paths = []
    for lam in shares:
        x = inv+lam*(physical-inv)
        m = (1-lam)*i+lam*f
        for dilution in (1., .999, .875, .54, .5, .25, 1/16, .001):
            offset = m*(1-dilution)/dilution
            paths.append(correlations(p, x+offset))
    return np.stack(paths)


def bounds(p, inv, total):
    masks = [np.arange(p.shape[1]-1) != j for j in range(-1, p.shape[1]-1)]
    coarse = np.array([off.envelope(p, inv, total, keep) for keep in masks])
    fine = np.array(off.fine(p, inv, total))
    return coarse, fine


class ContinuousStockFamily(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026122070)
        z, a, b = rng.uniform(-1, 1, (3, 4, 9))
        self.p = np.exp(-.054*z+.005*b)
        self.inv = 1.8*(1+.09*z+.012*a)
        self.total = 34.*(1+.064*z+.01*b)

    def test_every_omission_and_every_mixture_respects_both_bounds(self):
        args = (self.p, self.inv, self.total)
        coarse, fine = bounds(*args)
        self.assertEqual(coarse.shape, (9,))
        self.assertEqual(fine.shape, (9,))
        self.assertLess(max(coarse), 0.)
        self.assertLess(max(fine), 0.)
        actual = direct_family(*args)
        self.assertEqual(actual.shape, (104, 9))
        for cap in (coarse, fine):
            self.assertTrue(np.all(actual <= cap[None, :]+1.e-10))
        # Scaling units of both levels cannot alter a price-stock correlation.
        converted = bounds(2*self.p, 1000*self.inv, 1000*self.total)
        np.testing.assert_allclose(converted, (coarse, fine), atol=1.e-11)

    def test_normalized_grid_and_actual_ownership_are_different(self):
        i, f = ((x.min()+x.max())/2 for x in [self.inv, self.total])
        for lam in (0., .125, .5, 1.):
            for offset in (0., 7., 91.):
                m = (1-lam)*i+lam*f
                r, a = lam*f/m, m/(m+offset)
                normalized = 1+a*((1-r)*self.inv/i+r*self.total/f-1)
                literal = (self.inv+lam*(self.total-self.inv)+offset)/(m+offset)
                np.testing.assert_allclose(normalized, literal, rtol=1.e-14)
                if lam == .5:
                    self.assertGreater(r, .9)

    def test_limit_at_large_fixed_offsets(self):
        # At b -> infinity the common positive factor 1/b disappears from
        # correlation. Exponentiating a scaled level makes log differences
        # proportional to its first differences, without cancellation.
        coarse, fine = bounds(self.p, self.inv, self.total)
        for share in (0., .01, .5, .99, 1.):
            raw = self.inv+share*(self.total-self.inv)
            linear_limit = correlations(self.p, np.exp(raw/raw.max()))
            self.assertTrue(np.all(linear_limit <= np.minimum(coarse, fine)+1.e-10))

    def test_repeated_stock_level_and_uninformative_upper_bound(self):
        self.inv[:, 2] = self.inv[:, 1]
        self.total[:, 2] = self.total[:, 1]
        for ceiling in bounds(self.p, self.inv, self.total):
            self.assertTrue(np.all(correlations(self.p, self.inv) <= ceiling))
            self.assertTrue(np.all(correlations(self.p, self.total) <= ceiling))
        # The numerator can be positive. A negative-ratio bound is then inapplicable.
        for ceiling in bounds(self.inv, self.inv, self.total):
            np.testing.assert_array_equal(ceiling, np.ones(9))

    def test_invalid_price_ownership_and_calendar(self):
        keep = np.ones(8, bool)
        for bad in [keep.astype(int), keep[:-1], np.arange(8) < 1]:
            with self.assertRaises(ValueError):
                off.envelope(self.p, self.inv, self.total, bad)
        with self.assertRaises(ValueError):
            off.envelope(self.p, self.total, self.inv, keep)
        with self.assertRaises(ValueError):
            off.envelope(np.ones_like(self.p), self.inv, self.total, keep)
        with self.assertRaises(ValueError):
            off.envelope(self.p, self.inv*0, self.total, keep)

    def test_empirical_cpi_and_original_difference_pair_omissions(self):
        dates = [f'2024-{i:02d}' for i in range(1, 7)]
        stock = np.array([4., 6., 2., 2., 3., 9.])
        cpi = np.array([100., 101., 98., 104., 100., 102.])
        first = np.array([20., 8., 5., 12., 22., 17.])
        last = np.array([10., 15., 9., 2., 18., 23.])
        quotes = {t: dict(cpi=v) for t, v in zip(dates, cpi, strict=True)}
        daily = [dict(date=f'{d}-{day}', P=x) for d, a, b in zip(dates, first, last, strict=True)
                 for day, x in [('02', a), ('23', b), ('24', '')]]
        for rule, nominal in enumerate([.5*(first+last), last]):
            got = off.empirical(dates, stock, rule, quotes, daily)
            expected = correlations((nominal/cpi)[None], stock[None])
            np.testing.assert_allclose(got, expected, atol=1.e-12)
            self.assertEqual(len(got), len(stock))


class PublishedOffsets(unittest.TestCase):
    def test_archived_grids_and_paired_omissions(self):
        result = off.validate(read(off.OUT))
        parent = off.co.validate(read(off.co.OUT))
        for panel, checks in result['checks'].items():
            n = off.co.PLAN['panels'][panel]
            for rule, record in enumerate(checks):
                src = parent['results'][panel]['observed'][rule]
                self.assertAlmostEqual(record['full'], src['ps'])
                np.testing.assert_allclose(record['range'], src['sensitivity']['ps'])
                for model in off.PLAN['models']:
                    upper = np.array(result['levels'][str(n)][model])
                    wide = np.array(result['coarse'][str(n)][model])
                    self.assertEqual(len(upper), n)
                    self.assertTrue(np.all(upper <= wide))
                    self.assertLess(max(upper), -.69)
                    stats = record['results'][model]
                    self.assertAlmostEqual(stats['margin'], record['full']-upper[0])
                    self.assertGreater(stats['margin'], .2)
                    self.assertGreaterEqual(stats['min_margin'], record['range'][0]-max(upper[1:])-1.e-12)
                    self.assertLessEqual(stats['min_margin'], record['range'][0]-min(upper[1:])+1.e-12)
                    if panel == 'renamed':
                        self.assertEqual(stats['positive'], 6)
                        self.assertLess(stats['min_margin'], 0.)
                    else:
                        self.assertEqual(stats['positive'], n-1)
                        self.assertGreater(stats['min_margin'], 0.)
        for q in off.PLAN['q']:
            row = result['cross'][q]
            self.assertGreater(row['common_last'], 0)
            self.assertGreater(row['common_nearest'], 0)
            self.assertLess(row['monthly'], 0)
        self.assertAlmostEqual(result['cross']['common_last']['monthly'], -.24604044)
        self.assertAlmostEqual(result['cross']['monthly']['common_last'], .11512370)

    def test_changed_bounds_and_margins(self):
        v = read(off.OUT)
        for key in ('coarse', 'endpoint', 'margin', 'leave', 'sources'):
            w = deepcopy(v)
            stats = w['checks']['weekly_last'][0]['results']['O114']
            if key == 'coarse':
                w['coarse']['17']['O114'][2] = -1.
            elif key == 'endpoint':
                w['levels']['27']['R116'][0] = -1.
            elif key == 'margin':
                stats['margin'] += .1
            elif key == 'leave':
                stats['positive'] = 25
            else:
                w['cross']['monthly']['monthly'] = .8
            with self.assertRaises(ValueError):
                off.validate(w)


if __name__ == '__main__':
    unittest.main()

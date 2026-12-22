"""Portable checks of fixed-path turnover and same-corner comparisons."""
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import feed_shift_paths as sp
from scripts.lc_evidence.record import read


class ShiftPaths(TestCase):
    def test_own_normalization_and_dates(self):
        rng = np.random.default_rng(23)
        p, b = rng.normal(size=(2, 6, 69))
        f = p+b
        for lo,hi in sp.PLAN['windows'].values():
            scores, original = sp.calculations(p, f, (lo, hi))
            scaled, _ = sp.calculations(p*7.+.3, f*7.+.3, (lo, hi))
            for k in scores:
                np.testing.assert_allclose(scores[k], scaled[k], atol=1.e-12)
            for i in range(len(p)):
                lag, now, lead = [np.diff(p[i, lo-1+t:hi+t]) for t in (-1,0,1)]
                basis = b[i, lo:hi]
                lp, pp, fp, bp = [np.var(x) for x in [lag, now, lead, basis]]
                cross = np.cov(basis, lead, ddof=0)[0,1]
                err = np.var(lead-basis)
                bound = sp.ce.bound(hi-lo, False)
                self.assertAlmostEqual(scores['two'][i], (fp-lp-bp)/pp)
                self.assertAlmostEqual(scores['one'][i], (fp-pp)/pp)
                self.assertAlmostEqual(scores['centered'][i],
                                       ((bp-cross)**2-bound**2*(bp-fp+pp)*err)/pp**2)
                self.assertAlmostEqual(original[i], -np.corrcoef(basis, lead-basis)[0,1])

    def test_negative_remaining_variance_is_retained(self):
        # D = BB - FF + PP is negative here. It cannot be a denominator.
        v = sp.scores(1., .125, 2., .25, .125, .3)
        self.assertGreater(v['centered'], 0.)
        self.assertAlmostEqual(v['centered'], .3**2*.875*1.875)

    def test_parent_intersection_is_after_corner_intersection(self):
        z = {w:{k:np.zeros(128) for k in sp.METRICS} for w in sp.PLAN['windows']}
        limits = {w:{k:1. for k in sp.METRICS} for w in z}
        for k in sp.METRICS:
            z['short'][k][[0,9,10,25]] = 1.
            z['extended'][k][[1,9,10,26]] = 2.
        result = sp.summarize(z, limits)
        for w in z:
            self.assertEqual(result[w]['hits']['all'], dict(paths=4, parents=3))
        self.assertEqual(result['both']['all'], dict(paths=2, parents=1))
        with self.assertRaises(ValueError):
            sp.counts(np.ones(127, dtype=bool))

    def test_public_finite_support(self):
        v = sp.validate(read(sp.OUT))
        self.assertEqual(len(v['cases']), 4)
        expected = read(sp.sh.OUT)['windows']
        for w, target in v['targets'].items():
            slot = expected[w]['slots'][9]
            self.assertAlmostEqual(target['two'], -slot['remaining_two'])
            self.assertAlmostEqual(target['one'], slot['forward_shift'])
            self.assertGreater(target['centered'], 0.)
        for group in v['cases'].values():
            self.assertLess(group['extended']['ranges']['two'][-1], v['targets']['extended']['two'])
            self.assertEqual(group['both']['all'], dict(paths=0, parents=0))
            self.assertGreater(group['both']['centered']['parents'], 0)

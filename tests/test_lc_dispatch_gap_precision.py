import unittest
from math import log

import numpy as np

from scripts.lc_evidence import dispatch_gap_precision as gp


class TestGapPrecision(unittest.TestCase):
    @staticmethod
    def panel():
        # Only May and June have wide rounding widths. Same vintage on both sides.
        widths = {'2025-05': 10., '2025-06': 2.}
        return {d: (100., widths.get(gp.rnd._previous(d), .01),
                    100., widths.get(d, .01), 20., .01, 20., .01)
                for d in gp.es.DAYS}

    def test_band_edges_and_no_model_zero(self):
        a = np.array([[-1.], [1.]])
        for center, band, result in [(0., 0., [False, False]), (0., .01, [True, True]),
                                     (.01, .01, [False, True]), (-.01, .01, [True, False])]:
            np.testing.assert_array_equal(gp.hit(a, center, center, band)[:, 0], result)
        self.assertRaises(ValueError, gp.hit, np.zeros(1), -1., 1., .01)
        self.assertRaises(ValueError, gp.hit, a, .01, -.01, .01)

    def test_same_current_spot_in_both_columns(self):
        base = np.zeros((22, 4))
        alt = base.copy()
        alt[3:5, 0] = [.04, -.04]
        alt[3, 3] = -.04
        np.testing.assert_array_equal(gp.paired(base, base, alt), alt)
        alt[3, 3] = 0.
        self.assertRaises(AssertionError, gp.paired, base, base, alt)
        alt[3, 2] = .01
        self.assertRaises(ValueError, gp.paired, base, base, alt)

    def test_shared_output_and_stock_endpoints(self):
        levels = self.panel()
        y = np.zeros((22, 4))
        i = gp.es.DAYS.index(gp.FOCUS)
        lo, hi = gp.bounds(levels, y, y)
        self.assertAlmostEqual(lo[i, 1], log(98./110.))
        self.assertAlmostEqual(hi[i, 1], log(102./90.))
        paths = gp.common_errors(levels, y, y)
        self.assertAlmostEqual(paths['lower'][i-1, 1], log(110./100.))
        self.assertAlmostEqual(paths['lower'][i, 1], lo[i, 1])
        self.assertAlmostEqual(paths['lower'][i+1, 1], log(100./98.))
        self.assertAlmostEqual(paths['upper'][i-1, 1], log(90./100.))
        self.assertAlmostEqual(paths['upper'][i+1, 1], log(100./102.))
        self.assertAlmostEqual(paths['neutral'][i, 1], 0.)
        self.assertRaises(ValueError, gp.witnesses, levels[gp.FOCUS], 1.)
        for k in (1, 5):
            changed = list(levels[gp.FOCUS])
            changed[k] *= .5
            self.assertRaises(ValueError, gp.bounds, dict(levels, **{gp.FOCUS: changed}), y, y)

    def test_adaptive_address_vs_same_address(self):
        levels = self.panel()
        i = gp.es.DAYS.index(gp.FOCUS)
        y = np.zeros((22, 4))
        means = np.full_like(y, -.3)
        means[i, 1] = -.03
        model, raw = [], {'rows': {}}
        for j, d in enumerate(gp.es.DAYS):
            z = np.ones((512 if d == '2026-03' else 64, 4))
            z[::2, 1] = -1.
            if j != i:
                z[:, 0] = -1.
            model.append(z)
            mask = gp.es.matches(z, y[j]-means[j], .01)
            raw['rows'][d] = {'relaxed': {'matches': mask.tolist()}}
        report, details = gp.evaluate(levels, model, means, y, gp.bounds(levels, y, means),
                                      raw, 'relaxed', .01, 'base')
        self.assertEqual(report['every'], dict(months=0, addresses=0, shared=0))
        self.assertEqual(report['any'], dict(months=1, addresses=64, shared=1))
        self.assertEqual(report['any'], report['neutral'])
        self.assertEqual(report['lower'], report['upper'])
        self.assertEqual(report['published'], dict(months=1, addresses=32, shared=1))
        chosen = details[gp.FOCUS]['selected']
        self.assertFalse(set(chosen['lower']) & set(chosen['upper']))
        self.assertEqual(set(chosen['lower']) | set(chosen['upper']), set(chosen['any']))


if __name__ == '__main__':
    unittest.main()

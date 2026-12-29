"""Synthetic worker checks against the #793 technology, without reading any archive."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_commit_resources as source
from scripts.lc_evidence import dispatch_industry_worker as worker


def example():
    r = dict(lag=1., alpha_n=.32, alpha_s=.22, alpha_c=.16, A=1.08, a0=1.12,
             al=1.2, epsilon=2.1, chi=1., eta=1., gamma=np.array([1., 2., 3., 4.]),
             beta=.987, flex_k=.55, flex_star=.75)
    for suf, grid in [('1', np.arange(8)), ('2', np.arange(8, 72).reshape(8, 8))]:
        for name, data in dict(P=1.3-grid*.004, Q=.5+grid*.018, picked=.32+grid*.001,
                               flex=.34+grid*.01, omega=.29+grid*.003).items():
            r[name+suf] = data
        v = source.static_at(r, r['flex'+suf], suffix=suf)
        for name in ('wage', 'p0', 'pb', 'nd', 'nw', 'yb', 'output', 'y0'):
            r[name+suf] = v[name]
        r['cons'+suf] = v['consumption_W'][..., None]*np.array([1., .23, .28, .03])
    r['prob2'] = np.broadcast_to(np.arange(1., 9.)/36., (8, 8)).copy()
    r['M2'] = r['beta']*(r['cons1'][:, None, :]/r['cons2'])**r['gamma']
    r['bond1'] = (r['prob2']*r['M2'][:, :, 0]).sum(1)
    s, t = 4, 3
    c = dict(r=r, s=s, t=t)
    y = np.zeros(34)
    y[-1] = 1.
    y[14+t] = 32.  # plan slot, not realized flex
    y[23] = 11.   # quoted forward, not a CES price
    for name, key, columns, scale in (
        ('P', 'P', [22, *range(24, 32)], 1.),
        ('Q', 'Q', list(range(5, 14)), 1.7),
        ('f', 'flex', [1, *range(14, 14+t), 2, *range(15+t, 22)], 1.)):
        c[name] = scale*np.eye(34)[columns]
        y[columns] = np.r_[r[key+'1'][s], r[key+'2'][s]]/scale
    return c, y


class TestWorker(unittest.TestCase):
    def test_original_sdf_and_all_nine_nodes(self):
        c, y = example()
        ref = worker.baseline(c)
        self.assertLess(ref.pop('peak'), 1.e-12)
        v = worker.measure(c, y)
        for key, val in ref.items():
            assert_allclose(v[key], val, rtol=1.e-13)
        self.assertEqual(v['cw'].shape, (9,))
        self.assertEqual(v['MW'].shape, (8,))
        self.assertIsInstance(v['qW'], float)
        assert_allclose(v['qW'], c['r']['bond1'][c['s']], atol=1.e-13)
        self.assertGreater(abs(v['qW']-v['MW'].mean()), 1.e-5)

    def test_selected_receipt_and_repriced_sibling(self):
        c, y = example()
        r, s, t = c['r'], c['s'], c['t']
        y[2] = .95
        y[24] *= 1.3
        y[22] *= .9
        y[5] *= 1.25
        v = worker.measure(c, y)
        old = worker.baseline(c)
        for i in (0, 1, t+1):
            self.assertNotAlmostEqual(v['cw'][i], old['cw'][i])
        assert_allclose(v['cw'][[2, 3, 5, 6, 7, 8]], old['cw'][[2, 3, 5, 6, 7, 8]])
        assert_allclose(v['flex_price'][1+t], y[24+t]+.55*(.95-.75))
        assert_allclose(v['labor'], v['y0']/r['a0']+v['nd']+c['Q']@y/r['al'])
        assert_allclose(v['wage'], v['labor']*v['cw'])
        assert_allclose(v['qW'], r['beta']*v['cw'][0]*(r['prob2'][s]/v['cw'][1:]).sum())
        self.assertNotAlmostEqual(v['qW'], old['qW'])

    def test_higher_production_changes_labor_at_fixed_receipts(self):
        c, y = example()
        v = worker.measure(c, y)
        y[13] += .5
        u = worker.measure(c, y)
        assert_allclose(u['wage'], v['wage'])
        assert_allclose(u['labor']-v['labor'], np.r_[np.zeros(8), .5*1.7/1.2], atol=1.e-13)
        self.assertLess(u['cw'][8], v['cw'][8])
        self.assertGreater(u['qW'], v['qW'])

    def test_source_drift_is_rejected(self):
        for name, ix in [('nw2', (4, 1)), ('cons1', (4, 0)), ('M2', (4, 3, 0)),
                         ('bond1', 4), ('wage1', 4)]:
            with self.subTest(field=name):
                c, _ = example()
                c['r'][name][ix] += 1.e-6
                with self.assertRaisesRegex(ValueError, 'Original D'):
                    worker.baseline(c)

    def test_no_padding_or_fictitious_interior(self):
        c, y = example()
        for i, value in [(-1, .9), (2, 0.), (31, np.nan), (6, -.1)]:
            a = y.copy()
            a[i] = value
            with self.assertRaises(ValueError):
                worker.measure(c, a)
        with self.assertRaises(ValueError):
            worker.measure(c, y[:-1])
        c['r']['prob2'][4, 1] += .01
        with self.assertRaisesRegex(ValueError, 'probabilities'):
            worker.measure(c, y)


if __name__ == '__main__':
    unittest.main()

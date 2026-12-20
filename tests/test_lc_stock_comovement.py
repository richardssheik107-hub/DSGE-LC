"""Portable stock checks, using all within-path date pairs as an independent estimator."""
import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import stock_comovement as cm
from scripts.lc_evidence.record import read


RATIOS = ('pq', 'ps', 'qs', 'sd_ratio')


def paired(z):
    """All differences within each path. Never compare different paths."""
    a, b = np.triu_indices(z.shape[1], 1)
    return (z[:, a]-z[:, b]).ravel()


def reference(p, q, s):
    a, b, c = map(paired, (p, q, s))
    aa, bb, cc = (v @ v for v in (a, b, c))
    return dict(pq=(a @ b)/np.sqrt(aa*bb), ps=(a @ c)/np.sqrt(aa*cc),
                qs=(b @ c)/np.sqrt(bb*cc), sd_ratio=np.sqrt(cc/bb),
                p_rise=np.count_nonzero(p > 0),
                p_rise_draw=np.count_nonzero((p > 0) & (s < 0)),
                same=np.count_nonzero(((p > 0) & (q > 0)) | ((p < 0) & (q < 0))))


def stock_parts(p, total, free):
    """Compute the inverse log mean by relative changes, including exact ties."""
    d = np.diff(total, axis=1)
    growth = np.log1p(d/total[:, :-1])
    inv_mean = np.divide(growth, d, out=1./total[:, :-1], where=d != 0)
    a, c = paired(p), paired(growth)
    denom = np.sqrt((a @ a)*(c @ c))
    return [(a @ paired(np.diff(z, axis=1)*inv_mean))/denom for z in (free, total-free)]


def all_bounds(records):
    return {k: [min(item[k] for item in records), max(item[k] for item in records)]
            for k in RATIOS}


def observed(p, q, s):
    changes = np.diff(np.log(np.stack([p, q, s])), axis=1)
    panel = changes[:, None, :]
    raw = reference(*panel)
    raw['sensitivity'] = all_bounds([reference(*panel[:, :, np.arange(len(p)-1) != j])
                                     for j in range(len(p)-1)])
    return raw


def simulated(levels, comparison):
    dp, dq, ds = np.diff(np.log(levels[:3]), axis=2)
    out = reference(dp, dq, ds)
    out['contribution'] = stock_parts(dp, levels[2], levels[3])
    rows = [reference(dp[i:i+1], dq[i:i+1], ds[i:i+1]) for i in range(len(dp))]
    out['individual'] = all_bounds(rows)
    out['joint_signs'] = sum(r['pq'] > 0 and r['ps'] < 0 for r in rows)
    out['relative'] = [sum(item['ps'] <= ref['ps'] for item in rows) for ref in comparison]
    return out


def check(actual, expected):
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise AssertionError((list(actual), list(expected)))
        for k in expected:
            check(actual[k], expected[k])
    else:
        np.testing.assert_allclose(actual, expected, rtol=1.e-11, atol=1.e-12)


class StockMoments(unittest.TestCase):
    def test_zero_total_change_can_mask_ownership_moves(self):
        total = np.array([[10., 10., 11., 9., 9.]])
        free = np.array([[2., 6., 5., 4., 7.]])
        p = np.array([[-.8, .4, .1, -.6]])
        s = np.diff(np.log(total), axis=1)
        self.assertEqual(s[0, 0], 0)
        self.assertEqual(s[0, -1], 0)
        result = cm.contributions(p, s, total, free)
        check(result, stock_parts(p, total, free))
        self.assertLess(result[0], -1.)
        self.assertGreater(result[1], 0.)
        self.assertAlmostEqual(sum(result), np.corrcoef(p[0], s[0])[0, 1])
        check(cm.contributions(p, s, total*1000, free*1000), result)
        with self.assertRaises(ValueError):
            cm.contributions(p, s, total, total.copy())

    def test_constant_fraction_allocates_total_in_the_same_proportion(self):
        p = np.array([[1., -2., -4., 0.], [0., 1., 3., 2.]])
        total = np.array([[8., 7., 7., 8., 9.], [3., 4., 4., 8., 9.]])
        s = np.diff(np.log(total), axis=1)
        target = reference(p, p, s)['ps']
        check(cm.contributions(p, s, total, .25*total), np.array([.25, .75])*target)

    def test_per_path_centering_and_raw_sign_counts(self):
        p = np.array([[-1., 0., 1., 3.], [-12., -2., -8., -2.]])
        q = np.array([[0., 1., 2., 2.], [3., 11., 6., 4.]])
        s = np.array([[0., 1., -1., 0.], [8., 10., 9., 4.]])
        record = cm.scores(p, q, s)
        check(record, reference(p, q, s))
        self.assertEqual([record[k] for k in ('p_rise', 'p_rise_draw', 'same')], [2, 1, 2])
        # Both centering all paths at once and averaging path correlations fail here.
        self.assertGreater(abs(np.corrcoef(p.ravel(), q.ravel())[0, 1]-record['pq']), .1)
        avg = np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(p, q)])
        self.assertGreater(abs(record['pq']-avg), .01)
        shifted = cm.scores(p+[[2.], [15.]], q-[[2.], [15.]], s+15.)
        for k in RATIOS:
            self.assertAlmostEqual(record[k], shifted[k])
        self.assertNotEqual(shifted['p_rise'], record['p_rise'])

    def test_leave_one_preserves_differences_and_dates(self):
        p = np.array([3., 3., 7., 4., 9., 5., 4.])
        q = np.array([1., 2., 3., 9., 3., 6., 8.])
        s = np.array([5., 4., 4., 8., 6., 1., 7.])
        check(cm.market(p, q, s), observed(p, q, s))

    def test_simulated_window_and_individual_paths(self):
        rng = np.random.default_rng(2026122069)
        levels = np.exp(rng.normal(size=(4, 32, 69))*.1)
        levels[3] *= .25
        idx = np.arange(52, 69)
        empirical = [dict(ps=-.2), dict(ps=.35)]
        paths = dict(zip(('spot', 'q', 'physical', 'inv'), levels, strict=True))
        check(cm.model(paths, idx, empirical), simulated(levels[:, :, idx], empirical))

    def test_invalid_observations(self):
        a = np.array([[1., 2., 4.]])
        for x in (a*0, -a, a+np.nan):
            with self.assertRaises(ValueError):
                cm.growth(x)
        for x in (a*0, a+np.nan, a[:, :-1]):
            with self.assertRaises(ValueError):
                cm.scores(a, a, x)


class PublicStockMoments(unittest.TestCase):
    def test_all_public_panels(self):
        results = cm.validate(read(cm.OUT))['results']
        expected = {
            'weekly_last': (.3449, -.1525, .2020, -.2135, .0497, 1.4522, 26),
            'weekly_nearest': (.3449, -.1192, .2020, -.1461, -.0171, 1.4090, 26),
            'monthly': (.2404, -.3533, .2237, -.3875, -.2387, 1.9671, 16),
            'renamed': (.2224, -.4057, .3265, -.4680, -.2291, 1.5794, 7),
            'common_last': (.2701, -.3996, .2053, -.4146, .1501, 2.0078, 16),
            'common_nearest': (.2701, -.4419, .2053, -.4224, .1023, 1.7859, 16)}
        for name, values in expected.items():
            panel = results[name]
            avg, last = panel['observed']
            np.testing.assert_allclose([avg['pq'], avg['ps'], last['pq'], last['ps'],
                                        avg['qs'], avg['sd_ratio']], values[:-1], atol=5.1e-5)
            self.assertEqual(cm.PLAN['panels'][name]-1, values[-1])
            for k in ('qs', 'sd_ratio'):
                self.assertEqual(avg[k], last[k])
                self.assertEqual(avg['sensitivity'][k], last['sensitivity'][k])
            for policy, item in panel['models'].items():
                self.assertEqual(len(item['contribution']), 2)
                self.assertAlmostEqual(sum(item['contribution']), item['ps'], places=11)
                if policy in ('O114', 'R116'):
                    self.assertGreater(item['pq'], 0)
                    self.assertLess(item['contribution'][0], 0)
                    self.assertGreater(item['contribution'][1], 0)
                    self.assertEqual(item['relative'], [32, 32])
                else:
                    self.assertLess(item['pq'], 0)
        self.assertLess(results['weekly_last']['models']['O114']['contribution'][0], -1.)
        for a, b in [('weekly_last', 'weekly_nearest'), ('monthly', 'common_last'),
                     ('monthly', 'common_nearest')]:
            for key in cm.PLAN['policies']:
                left, right = [results[k]['models'][key] for k in [a, b]]
                # Relative counts refer to different empirical comparison values.
                for field in set(left)-{'relative'}:
                    self.assertEqual(left[field], right[field])

    def test_public_mutations(self):
        v = read(cm.OUT)
        for key in ('decomposition', 'relative', 'sign', 'common'):
            altered = deepcopy(v)
            row = altered['results']['common_last']['models']['O114']
            if key == 'decomposition':
                row['contribution'][0] += .1
            elif key == 'relative':
                row['relative'][1] = 33
            elif key == 'sign':
                row['p_rise_draw'] = row['p_rise']+1
            else:
                row['pq'] = 0.
            with self.assertRaises(ValueError):
                cm.validate(altered)


if __name__ == '__main__':
    unittest.main()

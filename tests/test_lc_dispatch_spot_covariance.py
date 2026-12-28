"""Synthetic monthly and address-level covariance identities for #672."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_spot_covariance as job


def sample():
    market, prices, quantities = [], [], []
    for i in range(22):
        u = np.tile([-1., 1.], 256 if i == 21 else 32)
        p = dict(trend=i+u, shock=u)
        q = dict(level=np.full_like(u, -2.*i), response=3.*u)
        # Input column order need not match across months.
        prices.append(p if i%2 else dict(reversed(p.items())))
        quantities.append(q if i%2 else dict(reversed(q.items())))
        market.append(np.column_stack((i+2.*u, -2.*i+3.*u, 7.*u, .5*u)))
    return market, prices, quantities


class SpotCovariance(unittest.TestCase):
    def test_exact_cross_terms_and_distinct_month_weights(self):
        market, prices, quantities = sample()
        result = job.decompose(market, prices, quantities)
        self.assertEqual(result['n'], 22)
        self.assertEqual(result['sign_tol'], 1.e-12)
        b, w, m = (result[k] for k in ('between', 'within', 'mixed'))
        self.assertEqual(b['cov'], [[40.25, -80.5], [-80.5, 161.]])
        self.assertEqual(w['cov'], [[4., 6.], [6., 9.]])
        self.assertEqual(m['cov'], [[44.25, -74.5], [-74.5, 170.]])
        self.assertEqual(b['price'], dict(shock=0., trend=-80.5))
        self.assertEqual(w['quantity'], dict(level=0., response=6.))
        self.assertEqual(m['cross'], dict(shock=dict(level=0., response=3.),
                                          trend=dict(level=-80.5, response=3.)))
        for row in (b, w, m):
            self.assertEqual(row['pq'], row['cov'][0][1])
            for side in ('price', 'quantity'):
                self.assertEqual(sum(row[side].values()), row['pq'])
        merged = np.concatenate(market)[:, :2]
        self.assertNotAlmostEqual(m['pq'], np.cov(merged.T, ddof=0)[0, 1])
        weights = np.concatenate([np.full(len(x), 1./(22*len(x))) for x in market])
        np.testing.assert_allclose(m['cov'], np.cov(merged.T, aweights=weights, ddof=0), atol=1.e-12, rtol=0.)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_deleting_each_month_recomputes_the_center_and_within_weights(self):
        market, prices, quantities = sample()
        for i, table in enumerate(market):
            deep = float(i == 21)
            u = prices[i]['shock']
            p = np.full_like(u, deep)
            response = (22. if deep else -1.)*u
            prices[i] = dict(level=p, shock=u)
            quantities[i] = dict(level=p, response=response)
            table[:, 0], table[:, 1] = p+u, p+response
        out = job.decompose(market, prices, quantities)
        self.assertAlmostEqual(out['between']['pq'], 21./22**2)
        self.assertAlmostEqual(out['within']['pq'], 1./22)
        loo = out['leave_one_out']
        b, w = loo['between']['pq'], loo['within']['pq']
        self.assertEqual((b['positive'], b['zero'], b['negative'], b['same']), (21, 1, 0, 21))
        self.assertAlmostEqual(b['minimum'], 0.)
        self.assertAlmostEqual(b['maximum'], 20./21**2)
        self.assertEqual(w, dict(positive=21, zero=0, negative=1, same=21, minimum=-1., maximum=2./21))
        self.assertEqual(loo['within']['quantity']['response'], w)
        self.assertEqual(loo['within']['price']['shock'], w)
        self.assertEqual(loo['within']['cross']['shock']['response'], w)
        self.assertEqual(loo['between']['cross']['level']['level'], b)
        self.assertEqual(loo['between']['price']['shock']['same'], 22)
        self.assertEqual(loo['between']['price']['shock']['zero'], 22)
        # Only the aggregate of the 22 deletions can be recovered.
        reverse = job.decompose(market[::-1], prices[::-1], quantities[::-1])
        self.assertEqual(reverse['leave_one_out']['within']['pq'], w)

    def test_branch_roundoff_may_exceed_absolute_covariance_tolerance(self):
        market, prices, quantities = sample()
        for p, q in zip(prices, quantities, strict=True):
            p['roundoff'] = 8.e-11*p['shock']
            q['roundoff'] = 7.e-11*p['shock']
        row = job.decompose(market, prices, quantities)['within']
        tolerance = job.bounds(row['cov'])
        for key in ('price', 'quantity', 'cross'):
            terms = row[key]
            total = (sum(sum(r.values()) for r in terms.values()) if key == 'cross' else sum(terms.values()))
            self.assertGreater(abs(total-row['pq']), 1.e-12)
            self.assertLessEqual(abs(total-row['pq']), tolerance[key])
        # Preserve monthly totals but break two signed addresses.
        prices[0]['roundoff'][:2] = [-2.e-10, 2.e-10]
        with self.assertRaisesRegex(ValueError, 'Each branch'):
            job.decompose(market, prices, quantities)

    def test_singleton_month_and_flat_contributions_have_a_zero_sign(self):
        market = [np.zeros((1, 4)) for _ in range(22)]
        parts = [dict(one=np.zeros(1)) for _ in range(22)]
        out = job.decompose(market, parts, parts)
        self.assertEqual(out['mixed']['pq'], 0.)
        for result in out['leave_one_out'].values():
            self.assertEqual(result['pq'], dict(positive=0, negative=0, zero=22, same=22,
                                                minimum=0., maximum=0.))

    def test_reject_missing_nonfinite_or_misaligned_inputs(self):
        for damage in ('missing', 'extra', 'names', 'empty', 'vector', 'market', 'imaginary', 'inf', 'nan'):
            market, prices, quantities = sample()
            if damage == 'missing':
                prices.pop()
            elif damage == 'extra':
                market.append(market[0])
            elif damage == 'names':
                quantities[0]['alias'] = quantities[0].pop('level')
            elif damage == 'empty':
                prices = [{} for _ in prices]
            elif damage == 'vector':
                prices[-1]['shock'] = prices[-1]['shock'][:, None]
            elif damage == 'market':
                market[-1] = market[-1][:, :3]
            elif damage == 'imaginary':
                quantities[0]['response'] = quantities[0]['response'].astype(complex)
            elif damage == 'inf':
                market[0][0, 3] = np.inf
            else:
                prices[-1]['trend'][0] = np.nan
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                job.decompose(market, prices, quantities)

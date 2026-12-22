"""Public checks. With --local FOLDER, verify the signed purchase rows without linprog."""
import sys
import unittest
from copy import deepcopy
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lc_evidence import advance_contracts as ac
from scripts.lc_evidence.record import close, read, require, rows

D = Fraction(1, 200)
MONTHS = range(3, 12)  # April through December, indexed from January.


def varying(lo, hi, price, k):
    """Eliminate the common intercept. Use exact decimal fractions."""
    left, right = [], []
    for i in MONTHS:
        past = price[i-k:i+1]
        left.append((lo[i], -max(past)-D))
        right.append((hi[i], -min(past)+D))
    # At scale s, a feasible intercept must be above every left line minus
    # the gap and below every right line plus the gap. Check switches of
    # either envelope and crossings at zero gap, including scale zero.
    candidates = {Fraction(0)}
    for (a,b), (c,d) in combinations(left+right, 2):
        if b != d and (c-a)/(b-d) > 0:
            candidates.add((c-a)/(b-d))

    def spread(s):
        return max(a+b*s for a,b in left)-min(c+d*s for c,d in right)

    gap, s = min((max(Fraction(0), spread(t)/2), t) for t in candidates)
    if gap > 0:
        slopes = [b-d for a,b in left for c,d in right if a-c+s*(b-d) == 2*gap]
        require(max(slopes) >= 0 and (s == 0 or min(slopes) <= 0), 'Supporting slopes')
    return gap, s


def fixed(unit, price, k):
    """Reconstruct active faces of the four fixed-weight optima from the file."""
    columns, months, signs = [
        ([0], [4,7,12], [-1,1,1]),
        ([0], [4,7,12], [-1,1,1]),
        ([0,2], [4,5,7,10], [-1,-1,1,-1]),
        ([0,1,3], [4,7,10,11,12], [1,1,-1,1,-1])
    ][k]
    d = float(D)
    use = np.array(months)-4
    y = np.asarray(unit[3:], dtype=float)
    z = np.array([[price[i-j] for j in range(k+1)] for i in MONTHS], dtype=float)
    face = np.column_stack([z[use][:, columns], np.ones(len(use)), signs])
    x = np.linalg.solve(face, y[use])
    weights = np.zeros(k+1)
    weights[columns] = x[:-2]
    require(weights.min() >= 0., 'Nonnegative coefficients')
    close(np.max(abs(y-z@weights-x[-2])), x[-1], 1.e-9)
    upper = x[-1]-d*(1.+weights.sum())
    # A signed contrast v with sum 0, L1 norm 1 and v'z <= -d per column
    # gives the lower bound v'y - d for every nonnegative weight vector.
    v = np.linalg.solve(face.T, np.r_[np.full(len(columns), -d), 0., 1.])
    close(v.sum(), 0., 1.e-10)
    close(abs(v).sum(), 1., 1.e-10)
    require((v@z[use]+d).max() <= 1.e-9, 'Supporting contrast')
    close(v@y[use]-d, upper, 1.e-9)
    return upper


def local(folder):
    record = ac.validate(read(ac.OUT))
    require(read(folder/'audit.json') == record, 'Same source archive')
    table = rows(folder/'purchases.csv', record['local_sha256']['purchases.csv'])
    require([r['month'] for r in table] == [f'2022-{i:02d}' for i in range(1,13)], 'Calendar')
    q, x, u, z = [[Fraction(r[key]) for r in table] for key in
                  ('tonnes', 'ten_thousand_yuan', 'unit_cost_yuan_kg', 'report_reference_yuan_kg')]
    lo, hi = [a-D for a in u], [a+D for a in u]
    for k in range(4):
        group = record['screen'][str(k)]
        flexible, scale = varying(lo, hi, z, k)
        common = fixed(u, z, k)
        close(group['fixed']['gap'], common, 1.e-9)
        close(group['flexible']['gap'], float(flexible), 1.e-9)
        if k == 2:
            require(flexible == Fraction(7739711,1504000) and scale == Fraction(9963,7520),
                    'Two-lag intersection')
        print(k, 'fixed', common, 'flexible', float(flexible))
    # Two different common transformations give exact mixtures at printed
    # precision without moving a single reference quote for rounding.
    for scale, shift in [(1,9), (Fraction(102,100),0)]:
        for i in MONTHS:
            bottom, top = min(z[i-3:i+1]), max(z[i-3:i+1])
            w = ((u[i]-shift)/scale-bottom)/(top-bottom)
            require(0 <= w <= 1 and u[i] == shift+scale*((1-w)*bottom+w*top), 'Three-lag mixture')
    # Sensitivity only. Intersect the reported unit price with the interval
    # implied by the rounded quantity and invoice amount of the same month.
    lower = [max(l, 10*(a-D)/(b+D)) for l,a,b in zip(lo,x,q, strict=True)]
    upper = [min(h, 10*(a+D)/(b-D)) for h,a,b in zip(hi,x,q, strict=True)]
    require(all(l <= h for l,h in zip(lower, upper, strict=True)), 'Row intervals')
    refined = varying(lower, upper, z, 2)[0]
    close(float(refined), 5.146568787855421, 1.e-9)
    print('Two-lag lower bound including row precision', float(refined))


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = ac.validate(read(ac.OUT))

    def test_obligations(self):
        lot, capacity = (self.v['terms'][key] for key in ('rj', 'trade1'))
        self.assertEqual(lot['gross_lot_percent'], [35,45,20])
        self.assertEqual(lot['prepayment_10k'], 700)
        self.assertEqual(lot['balance_if_fully_offset_10k'], 4148)
        self.assertAlmostEqual(lot['advance_fraction'], 700/4848)
        self.assertEqual([capacity[k] for k in ('pilot_percent','commercial_percent')], [100,50])
        self.assertIsNone(lot['realised_delivery'])
        self.assertIsNone(lot['prepared_tonnes'])
        self.assertIsNone(capacity['prepared_tonnes'])
        changed = deepcopy(self.v)
        changed['terms']['trade1']['prepared_tonnes'] = 0
        with self.assertRaises(ValueError):
            ac.validate(changed)

    def test_common_window(self):
        self.assertEqual(self.v['plan']['common_months'], list(range(4,13)))
        self.assertEqual(self.v['plan']['rounding'], float(D))
        s = self.v['screen']
        for name, expected in [('fixed', [14.6054618244,14.6054618244,11.4252783435,7.0198953623]),
                               ('flexible', [14.6054618244,14.2627975585,5.1460844415,0.])]:
            np.testing.assert_allclose([s[str(k)][name]['gap'] for k in range(4)],
                                       expected, atol=1.e-8, rtol=0.)
        self.assertEqual(s['2']['flexible']['outside_unadjusted'], [5,7])
        self.assertEqual(s['3']['flexible']['outside_unadjusted'], [7])
        # The same three lags with fixed weights still have a positive gap.
        self.assertGreater(s['3']['fixed']['gap'], 7.)

    def test_synthetic_envelopes(self):
        # Public synthetic controls exercise the LP without disclosing the table.
        for shift in [1,3]:
            z = [Fraction(80+(i*7+shift*i*i)%23) for i in range(12)]
            u = [Fraction(100+(i*11+i*i)%29) for i in range(12)]
            for k in range(4):
                exact, _ = varying([a-D for a in u], [a+D for a in u], z, k)
                fit = ac.envelope(np.asarray(u, dtype=float), np.asarray(z, dtype=float), k, True)
                self.assertAlmostEqual(fit['gap'], float(exact), places=8)

    def test_annual_precision(self):
        p, q = self.v['periods'], self.v['quality']
        self.assertEqual([p[k]['below_market'] for k in ('early','later','year')], [4,6,10])
        self.assertAlmostEqual(q['monthly_tonnes'], q['annual'][0])
        self.assertAlmostEqual(q['monthly_amount_10k']-q['annual'][1], -.02)
        self.assertGreater(q['max_discrepancy_per_kg'], .005)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--local':
        local(Path(sys.argv[2]))
    else:
        unittest.main()

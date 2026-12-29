"""#840. Synthetic schedules and an independent audit of the disjunction."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_industry_exclusive as src


P = (.97, .45, .8)


def boxes(case):
    # In units of rho**t the flat opening forces only mature equipment
    # and J0=0. The final two increments may come from J1 or J2.
    base = .97**np.arange(6)[:, None]
    lo = np.ones((6, 2))
    hi = lo.copy()
    hi[4] = 1.45
    if case == 'exclusive':
        # Both lines may choose J1 or J2, so alternate the starts.
        lo[5] = 1.8
    else:
        # The second line requires both J1 and J2. If the first line can
        # choose either, no date is a forced overlap in isolation.
        lo[4, 1] = 1.45
        lo[5] = [1.8, 2.25]
        if case == 'both':
            lo[4, 0] = 1.45
    hi[5] = lo[5]
    return base*lo, base*hi


def replay(x, n):
    m, b1, b2, z1, z2 = x[:5]
    out = []
    for t in range(n):
        out.append(m+.45*z1+.8*z2)
        start = x[5+t] if t+3 < n else 0.
        m, b1, b2, z1, z2 = .97*(m+z2), b2, start, b1, .97*z1
    return np.array(out)


class ExclusiveTests(unittest.TestCase):
    def checked(self, lo, hi, limit=4096):
        d, s = src.solve(lo, hi, P, limit)
        json.dumps([d,s], allow_nan=False)
        n = len(lo)
        records = d['checks']
        self.assertEqual(s['calls'], len(records))
        self.assertEqual(s['calls'], s['screening_calls']+s['recursive_calls'])
        self.assertLessEqual(s['recursive_calls'], limit)
        self.assertEqual(s['calls'], len({(r['line'],tuple(r['zeros'])) for r in records}))
        G = np.column_stack([replay(x, n) for x in np.eye(5+max(n-3, 0))])
        for r in records:
            i = r['line']
            zeros = [5+j for j in r['zeros']]
            if r['feasible']:
                x = np.array(r['cohorts'])
                self.assertTrue((x >= 0.).all() and (x[zeros] == 0.).all())
                k = replay(x, n)
                assert_allclose(k, r['stock'], rtol=1.e-12)
                self.assertTrue((lo[:,i] <= k*(1.+1.e-9)).all())
                self.assertTrue((hi[:,i] >= k*(1.-1.e-9)).all())
            elif r['feasible'] is False:
                y = np.asarray(r['weights'])
                self.assertGreaterEqual(y.min(), 0.)
                self.assertAlmostEqual(y.sum(), 1.)
                cost = (y[n:]-y[:n])@G
                self.assertGreaterEqual(np.delete(cost, zeros).min(), -1.e-12)
                bound = (y[:n]@lo[:, i]-y[n:]@hi[:, i])/d['scales'][i]
                self.assertGreater(bound, 0.)
                self.assertAlmostEqual(bound, r['separation'], places=12)
        return d,s

    def test_no_date_forced_but_jointly_impossible(self):
        lo, hi = boxes('either')
        d, s = self.checked(lo, hi)
        self.assertTrue(s['ok'] and s['independent'])
        self.assertFalse(s['exclusive'])
        self.assertEqual(s['status'], 'exclusive_infeasible')
        self.assertEqual((s['both'], s['forced']), (0, [0, 2]))
        self.assertGreater(s['cache_hits'], 0)
        self.assertEqual(s['leaves'], s['branches']+1)
        records = d['checks']

        def audit(node, zeros):
            if node['kind'] == 'excluded':
                cert = records[node['proof']]
                self.assertFalse(cert['feasible'])
                self.assertEqual(set(cert['zeros']), zeros[cert['line']])
                return
            self.assertEqual(node['kind'], 'split')
            j = node['date']
            self.assertEqual(len(node['children']), 2)
            for index in node['checks']:
                self.assertGreater(records[index]['cohorts'][5+j], 0.)
            for i, child in enumerate(node['children']):
                restriction = list(zeros)
                restriction[i] = zeros[i] | {j}
                audit(child, restriction)
        audit(d['tree'], [set(), set()])

    def test_same_period_forced_requires_no_search(self):
        d, s = self.checked(*boxes('both'), limit=0)
        self.assertEqual(s['status'], 'forced_both')
        self.assertTrue(s['ok'] and s['independent'] and not s['exclusive'])
        self.assertEqual(s['both'], 1)
        self.assertEqual(s['recursive_calls'], 0)
        self.assertEqual(d['tree']['date'], 1)
        for i, index in enumerate(d['tree']['checks']):
            proof = d['checks'][index]
            self.assertEqual((proof['line'], proof['zeros'], proof['feasible']), (i, [1], False))

    def test_joint_witness_in_original_units(self):
        lo, hi = boxes('exclusive')
        scale = np.array([1.e-3, 1.e5])
        d, s = self.checked(lo*scale, hi*scale)
        self.assertEqual(s['status'], 'exclusive_feasible')
        self.assertTrue(s['exclusive'])
        self.assertEqual(s['screening_calls'], 2+2*s['visible'])
        starts = np.array([d['checks'][k]['cohorts'][5:] for k in d['witness']])
        self.assertTrue((starts.sum(1) > 0.).all())
        self.assertFalse((starts > 0.).all(0).any())

    def test_no_visible_start(self):
        lo, hi = boxes('both')
        d, s = self.checked(lo[:3], hi[:3])
        self.assertTrue(s['exclusive'])
        self.assertEqual((s['visible'], s['both'], s['forced']), (0, 0, [0, 0]))
        self.assertEqual(d['forced'], [])

    def test_independent_failure_blocks_composition_claims(self):
        lo, hi = boxes('both')
        lo[1, 0] = hi[1, 0] = .2
        d, s = self.checked(lo, hi)
        self.assertEqual(s['status'], 'independent_infeasible')
        self.assertIsNone(s['exclusive'])
        self.assertIsNone(s['both'])
        self.assertFalse(d['singles'])

    def test_unresolved_budget_and_unverified_solver(self):
        lo, hi = boxes('either')
        d, s = self.checked(lo, hi, limit=0)
        self.assertFalse(s['ok'])
        self.assertEqual(s['status'], 'unresolved')
        self.assertIsNone(s['exclusive'])
        self.assertIsNone(d['witness'])
        with patch.object(src.cohorts, '_phase', return_value=SimpleNamespace(status=2, success=False)):
            d, s = self.checked(lo, hi)
        self.assertIsNone(s['independent'])
        self.assertIsNone(s['exclusive'])
        self.assertFalse(s['ok'])
        self.assertIsNone(d['checks'][0]['feasible'])

    def test_invalid_budget_and_boxes(self):
        lo, hi = boxes('both')
        for v in (-1, .5, True, 4097):
            with self.assertRaises(ValueError):
                src.solve(lo, hi, P, v)
        for a in (lo[:, :1], np.zeros_like(lo), 2.*hi, lo*np.nan):
            with self.assertRaises(ValueError):
                src.solve(a, hi, P)


if __name__ == '__main__':
    unittest.main()

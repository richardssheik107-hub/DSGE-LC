"""Independent finite-window inventory check at the next-contract ceiling.

Reconstruct levels with a stacked solution, center using telescoping sums,
then solve the dual in the space of moment and capacity multipliers.
"""
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import feed_frontier as ff

fr = ff.fr
KEY = '214_buffer_peak_4_joint_direct'
LO, HI = 53, 68
N = HI - LO


def levels(a):
    """Solve the entire dated system and recover directional changes in model units."""
    m = a.m
    news = np.delete(fr.forcing(), 3, axis=1)
    j = fr.derivatives(a)
    rhs = np.zeros((69, a.width, 83))
    rhs[0, :3, :3] = np.diag(m.p.shock_scales[:3] / m.scale[:3])
    rhs[1:, :m.ns] = j['td'] @ news[:-1].transpose(0, 2, 1)
    rhs[:-1, m.ns:] = -(j['fd'] @ news[:-1].transpose(0, 2, 1)
                         + j['fdp'] @ news[1:].transpose(0, 2, 1))
    path = a.factor(68).solve(rhs.reshape(-1, 83)).reshape(rhs.shape)
    step = 1.e-25j
    _, data = fr.decode(a, step*path.transpose(0, 2, 1).reshape(-1, a.width),
                        step*news.reshape(-1, 5))
    names = ['spot', 'q', 'q_sc', 'q_mica', 'physical', 'inv', 'earmarked', 'client',
             'due', 'physical_delivery', 'ds']
    return {k: data[k].imag.reshape(69, 83)/step.imag for k in names}


def lag(values, n=1):
    return np.pad(values, ((n, 0), (0, 0)))[:len(values)]


def cross(x, y):
    """Expected centered product by shock, with no arrivals before zero.

    A response at age j occurs HI-max(LO,j) times on the diagonal. For each
    arrival the sum of changes collapses to the two endpoint levels.
    """
    count = HI - np.maximum(LO, np.arange(HI))
    dx = np.diff(x[:HI], axis=0, prepend=0.)
    dy = np.diff(y[:HI], axis=0, prepend=0.)
    ends = (x-lag(x, N))[:HI]*(y-lag(y, N))[:HI]
    return (count @ (dx*dy) - ends.sum(axis=0)/N)/(N-1)


def prefix(flow, months):
    """The steady balance for a fixed settlement time equals months times flow."""
    accum = flow.cumsum(axis=0)
    return (accum-lag(accum, months))/months


def certify(cost, eq, cap):
    """For shares w>=0 with sum 1, eq@w=0 and cap@w<=0, seek the best
    lower bound min_j(cost + a@eq + b@cap)_j with b nonnegative.
    """
    A = np.column_stack((np.ones(len(cost)), -eq.T, -cap.T))
    objective = np.r_[-1., np.zeros(len(eq)+len(cap))]
    result = linprog(objective, A_ub=A, b_ub=cost, method='highs-ipm',
                     bounds=[(None, None)]*(1+len(eq)) + [(0., None)]*len(cap),
                     options={'primal_feasibility_tolerance': 1.e-9,
                              'dual_feasibility_tolerance': 1.e-9})
    if not result.success:
        raise AssertionError(result.message)
    w = -result.ineqlin.marginals
    k = len(eq)+1
    b = np.maximum(result.x[k:], 0.)
    strict_lower = (cost + result.x[1:k] @ eq + b @ cap).min()
    error = max(abs(w.sum()-1.), -w.min(), np.abs(eq @ w).max(), (cap @ w).max(),
                abs(w @ cost - strict_lower))
    if not np.isfinite([error, strict_lower]).all() or error > 1.e-8:
        raise AssertionError(('certificate', error))
    return strict_lower


class FixedSettlement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = fr.fa.Access(*fr.CASES[KEY])
        cls.z = levels(cls.a)
        cls.anchor = {k: float(cls.a.anchor[k][0]) for k in cls.z}
        cls.y = {k: u/cls.anchor[k] for k, u in cls.z.items()}
        cls.frontier = fr.read(ff.OUT)
        cls.data = fr.read(fr.qa.OUT)['sessions']['extended']

    def test_flow_and_calendar(self):
        bar, z, y = self.anchor, self.z, self.y
        self.assertEqual(fr.PLAN['calendar']['extended'], [LO, HI])
        self.assertEqual(z['spot'].shape, (69, 83))
        self.assertGreater(min(bar.values()), 0.)
        self.assertAlmostEqual(bar['physical'], bar['inv']+bar['earmarked']+bar['client'])
        self.assertAlmostEqual(bar['physical_delivery'], bar['due']+bar['ds'])
        np.testing.assert_allclose(z['physical'], z['inv']+z['earmarked']+z['client'], atol=1.e-13)
        np.testing.assert_allclose(y['earmarked'], y['client'], atol=1.e-13)
        np.testing.assert_allclose(y['due'], lag(y['earmarked']), atol=1.e-13)
        np.testing.assert_allclose(z['physical_delivery'], z['due']+z['ds'], atol=1.e-13)
        np.testing.assert_allclose(z['physical_delivery'], z['q'] + self.a.m.loss*lag(z['physical'])
                                   - z['physical'], atol=1.e-13)
        p, q, s = y['spot'], y['q'], y['physical']
        r = y['q_mica'] - y['q_sc']
        g = np.column_stack([cross(x, u) for x, u in
                             [(p,p), (q,q), (s,s), (r,r), (p,q), (p,s), (q,s)]])
        ref = fr.read(fr.OUT)['cases'][KEY]['windows']['extended']
        np.testing.assert_allclose(g, np.asarray(ref['moments'])[:, [0,1,2,6,7,8,12]],
                                   atol=1.e-15, rtol=1.e-8)

    def test_all_books(self):
        rec = self.frontier['cases'][KEY]
        cap = self.frontier['limits']['max']
        self.assertEqual(cap, fr.read(ff.cap.OUT)['ceilings']['next'][-1])
        t = np.asarray(self.data['common_last'][-1])
        monthly = np.asarray(self.data['monthly'][-1])
        self.assertLess(monthly[12], 0.)
        self.assertLess(monthly[12]+.5*monthly[8], 0.)
        self.assertLess(t[12]+.5*t[8], 0.)
        self.assertGreater(t[12], 0.)
        z, y, bar = self.z, self.y, self.anchor
        p, q = y['spot'], y['q']
        r = y['q_mica']-y['q_sc']
        pv = cross(p, p)
        self.assertGreater(pv.min(), 0.)
        eq = np.stack([cross(q,q), cross(p,q), cross(r,r)])/pv - t[[1,7,6], None]
        positions = np.asarray(rec['H'])
        bounds = (np.vstack((positions, -positions))-cap*np.asarray(rec['r']))/pv
        free, locked = y['inv'], y['earmarked']
        books = [free, locked, lag(free), lag(locked)]
        tau = self.a.m.tau
        self.assertTrue(0. < tau < 1.)
        other = (z['ds'] + (1.-tau)*z['due'])/(bar['ds'] + (1.-tau)*bar['due'])
        # tau cancels from the relative response of a toll shipment.
        for flow in [y['due'], other]:
            for k in range(1, HI+1):
                books.append(prefix(flow, k))
            # Ages >= HI never have a new arrival inside the window. The
            # steady normalization scales all longer prefixes by HI/k.
            np.testing.assert_allclose(prefix(flow, HI)[:HI],
                                       prefix(flow, 2*HI)[:HI]*2, atol=1.e-15)
        self.assertEqual(len(books), 140)
        values = np.array([[certify(cross(x, b)/pv, eq, bounds) for b in books]
                           for x in (q, q+.5*p)])
        self.assertGreater(values.min(), 0.)
        np.testing.assert_allclose(values[:, :4],
                                   [[.898012789, .708939987, 1.616905622, .813006249],
                                    [.228304352, .853272298, 2.935674456, 1.166382423]],
                                   atol=1.e-8, rtol=0.)
        for start, lowest in [(4, [.002239498, .003463279]), (72, [.004462557, .003963651])]:
            subset = values[:, start:start+HI]
            np.testing.assert_array_equal(subset.argmin(1), [HI-1, HI-1])
            np.testing.assert_allclose(subset.min(1), lowest, atol=1.e-8, rtol=0.)


if __name__ == '__main__':
    unittest.main()

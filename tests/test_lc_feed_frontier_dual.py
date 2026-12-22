"""Independent leading hedge check using the news-date price surprise simplex.

Only four designs survive the output and covariance restrictions in either
window. Reprice each survivor from a zero-position equilibrium. Published
cross-products suffice to establish exclusion of the other designs.
"""
import unittest

import numpy as np
from scipy.optimize import linprog

from model.dsge import linear_re as lr
from scripts.lc_evidence import feed_response as fr


EXPECTED = {
    '214_buffer_peak_4_joint_direct': (1.3819043803, 2.1999356577),
    'same_all_peak_1_plants_direct': (3.4919687462, 3.5024371959),
    'same_all_peak_1_plants_buffer': (3.7577100907, 3.7705292471),
    '214_buffer_peak_1_plants_direct': (4.3886874168, None),
}
EARLY = {
    'same_all_peak_1_plants_direct': (3.5585002471, 4.2018119210),
    'same_all_peak_1_plants_buffer': (3.9098235098, 4.3871709907),
    '214_buffer_peak_1_plants_direct': (4.3886874168, None),
}
SUBSETS = {
    'all': (np.arange(83), EXPECTED),
    'early': (np.array([j for j, k in enumerate(fr.SHOCKS)
                        if j < 3 or int(k.split('/')[-2]) > 0]), EARLY),
    'no_equipment': (np.r_[0:3, 51:83], {}),
    'no_ore': (np.arange(51), EXPECTED),
}
GROUPS = ([1, 7], [1, 7, 6])
OPTIONS = dict(primal_feasibility_tolerance=1.e-9, dual_feasibility_tolerance=1.e-9)


class FixedPosition(fr.fa.Access):
    """Set holdings directly. Do not first solve the native four-sign portfolio."""

    def __init__(self, m, h):
        sol = lr.solve_linear(m, h)
        self.m, self.hedge = m, sol['holdings']
        self.center = m.center.copy()
        self.center[m.hslice] = h
        self.width = m.ns + m.npositive
        self.keep = np.r_[0:11, 13:m.nu]
        self.G, self.T = sol['policy'], sol['transition']
        self.quality = {}
        self.J = j = dict(sol['derivatives'])
        j.update(self.differentials())
        self.H = j['fxp'] + j['fyp'] @ self.G
        self.L = j['fy'] + self.H @ j['ty']
        self.error = sol['linear_equation_max_residual']

    def exposures(self):
        m = self.m
        x, y = fr.solve(self, fr.derivatives(self), fr.forcing())
        np.testing.assert_allclose(y[1:, :, 0], y[:-1, :, 4], atol=1.e-11, rtol=0.)
        np.testing.assert_allclose(y[:, 3], 0., atol=1.e-11)
        # All later responses are known at the message date. Only the first
        # settlement and first consumption innovation price the one-month risk.
        keep = np.r_[0:3, 4:84]
        spot = y[0, keep, 0] * m.c0.spot
        kernel = -x[0, keep, m.ns+8:m.ns+11] * np.array(m.p.gamma[1:])
        return y[:, keep], spot, kernel


def moments(y, dates):
    """Each arrival adds a shifted column to the finite centered statistic."""
    lo, hi = dates
    response = np.stack((y[:, :, 0], y[:, :, 1], y[:, :, 11]-y[:, :, 10]), axis=0)
    changes = np.diff(response, axis=1, prepend=0.)
    idx = np.arange(lo, hi)[:, None] - np.arange(hi)
    z = np.where(idx[None, :, :, None] >= 0, changes[:, idx], 0.)
    p, q, r = z - z.mean(1, keepdims=True)
    return np.stack([a.sum((0, 1))/(hi-lo-1) for a in (p*p, q*q, p*q, r*r)], axis=1)


def per_surprise(m, spot, kernel):
    """With common curvature an owner annuitizes the surprise transfer."""
    marginal = -np.asarray(m.p.gamma[1:])*(1.-m.p.beta)/m.c0.consumption[1:]
    # In the simplex of conditional price-innovation shares, each column
    # contributes its covariance divided by its own settlement variance.
    base = kernel/spot[:, None]
    common = (base/marginal).sum(1)/(1./marginal).sum()
    return (common[:, None]-base)/(marginal*m.c0.q)


def minimum(x, differences):
    """Return a feasible surprise mix and lower certificate via a signed face."""
    # Row scales are immaterial to the null space.
    e = differences/np.max(abs(differences), axis=1)[:, None]
    face = np.concatenate((x.T, -x.T))
    k, n = e.shape
    fit = linprog(np.r_[np.zeros(n), 1.], A_ub=np.c_[face, -np.ones(6)], b_ub=np.zeros(6),
                  A_eq=np.c_[np.vstack((np.ones(n), e)), np.zeros(k+1)], b_eq=np.r_[1., np.zeros(k)],
                  method='highs-ipm', options=OPTIONS)
    if not fit.success:
        raise AssertionError(fit.message)
    w = fit.x[:-1]
    z = np.maximum(-fit.ineqlin.marginals, 0.)
    z /= z.sum()
    # Every feasible w has e@w=0. The minimum column of this weighted
    # combination of signed positions bounds any feasible maximum below.
    low = (z @ face - fit.eqlin.marginals[1:] @ e).min()
    return w, low


class SurpriseMix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = fr.read(fr.OUT)['cases']
        cls.targets = {key: np.array(v['common_last'][-1])
                       for key, v in fr.read(fr.qa.OUT)['sessions'].items()}

    def test_published_frontier(self):
        path = fr.VERIFY/'lc_evidence_feed_frontier_20261223.json'
        cases = fr.read(path)['cases']
        self.assertEqual(set(cases), set(self.ref))
        for period in self.targets:
            for key, item in cases.items():
                for group, (idx, feasible) in SUBSETS.items():
                    full = item['windows'][period][group]
                    for i, label in enumerate(('volume', 'routes')):
                        answer = full[label]['exact']
                        match = feasible.get(key, (None, None))[i] if period == 'extended' else None
                        if match is None:
                            self.assertIsNone(answer, (key, period, label, group))
                        else:
                            self.assertAlmostEqual(answer['value'], match, places=7)
                            # Reported shares of settlement surprise and of
                            # centered changes have different denominators.
                            news, centered = [np.array([answer[k].get(str(j), 0.)
                                              for j in range(len(idx))]) for k in ('news', 'centered')]
                            r = np.array(item['r'])[idx]
                            h = np.array(item['H'])[:, idx]
                            g = np.array(self.ref[key]['windows'][period]['moments'])[idx, 0]
                            self.assertAlmostEqual(news.sum(), 1., places=8)
                            np.testing.assert_allclose(h @ (news/r), answer['book'], atol=1.e-8, rtol=0.)
                            x = (news/r)*g
                            np.testing.assert_allclose(x/x.sum(), centered, atol=1.e-8, rtol=0.)

    def test_scope_and_exclusions(self):
        self.assertEqual(set(self.ref), set(fr.CASES))
        self.assertEqual(len(self.ref), 16)
        self.assertEqual(set(self.targets), {'short', 'extended'})
        for period, t in self.targets.items():
            for key, item in self.ref.items():
                g = np.asarray(item['windows'][period]['moments'])
                self.assertEqual(g.shape, (83, 15))
                self.assertGreater(g[:, 0].min(), 0.)
                for i, cols in enumerate(GROUPS):
                    for group, (idx, feasible) in SUBSETS.items():
                        if period == 'extended' and feasible.get(key, (None, None))[i] is not None:
                            continue
                        # Rule out a match before imposing portfolio or collateral bounds.
                        d = g[idx][:, cols]/g[idx, 0, None] - t[cols]
                        proof = linprog(np.zeros(len(cols)), A_ub=-d, b_ub=-np.ones(len(d)),
                                        bounds=(None, None), options=OPTIONS)
                        self.assertTrue(proof.success, (key, period, cols, group))
                        self.assertGreater((d @ proof.x).min(), .99999)

    def test_news_date_repricing(self):
        t = self.targets['extended']
        for key, pair in EXPECTED.items():
            m = fr.fa.Materials(*fr.CASES[key])
            zero = FixedPosition(m, (0., 0.))
            self.assertLess(zero.error, 1.e-8)
            y, spot, kernel = zero.exposures()
            self.assertGreater(abs(spot).min(), 1.e-14)
            positions = per_surprise(m, spot, kernel)
            np.testing.assert_allclose(positions.sum(1), 0., atol=1.e-8)
            native = spot[:3]**2
            h0 = native @ positions[:3]/native.sum()*m.c0.q
            np.testing.assert_allclose(h0, self.ref[key]['portfolio'], atol=1.e-8, rtol=0.)
            g = moments(y, fr.PLAN['calendar']['extended'])
            old = np.asarray(self.ref[key]['windows']['extended']['moments'])
            np.testing.assert_allclose(g, old[:, [0, 1, 7, 6]], atol=1.e-14, rtol=1.e-8)
            for cols, expected in zip(GROUPS, pair, strict=True):
                if expected is None:
                    continue
                d = (g[:, 1:1+len(cols)] - g[:, 0, None]*t[cols]).T / spot**2
                for idx, feasible in SUBSETS.values():
                    minimum_holdings = feasible.get(key, (None, None))[len(cols)-2]
                    if minimum_holdings is not None:
                        weights, bound = minimum(positions[idx], d[:, idx])
                        self.assertLess(np.abs(d[:, idx] @ weights).max(), 1.e-7)
                        self.assertAlmostEqual(np.abs(weights @ positions[idx]).max(), bound, places=7)
                        self.assertAlmostEqual(bound, minimum_holdings, places=7)
                w, low = minimum(positions, d)
                self.assertGreaterEqual(w.min(), -1.e-12)
                self.assertAlmostEqual(w.sum(), 1., places=10)
                var = w/spot**2
                observed = var @ g
                np.testing.assert_allclose(observed[1:1+len(cols)]/observed[0], t[cols],
                                           atol=1.e-8, rtol=0.)
                h = w @ positions
                need = np.abs(h).sum()/2.
                self.assertAlmostEqual(h.sum(), 0., places=8)
                self.assertAlmostEqual(need, low, places=7)
                self.assertAlmostEqual(need, expected, places=7)
                h *= m.c0.q
                self.assertGreater(m.p.beta*m.c0.next_bonds[3]-m.p.collateral_bar*m.c0.spot*abs(h[2]), 0.)
                changed = FixedPosition(m, h[:2])
                self.assertLess(changed.error, 1.e-8)
                y1, surprise1, kernel1 = changed.exposures()
                np.testing.assert_allclose(y1, y, atol=1.e-10, rtol=0.)
                covariances = (var*surprise1) @ kernel1
                np.testing.assert_allclose(covariances, covariances[0], atol=1.e-8, rtol=0.)


if __name__ == '__main__':
    unittest.main()

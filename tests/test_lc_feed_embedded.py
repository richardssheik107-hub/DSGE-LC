"""Explicit lock variable, price surprise shares and independently rebuilt invoices."""
import copy
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import feed_embedded as e
from scripts.lc_evidence.record import read

TARGET = '214_buffer_peak_4_joint_direct'
LP = dict(method='highs-ipm', options=dict(primal_feasibility_tolerance=1.e-9,
                                          dual_feasibility_tolerance=1.e-9))


def explicit(a, target, g):
    """Use the shares of price surprises. Keep x explicit, do not eliminate any constraint."""
    spot = np.array(a['r'])
    h = np.c_[np.asarray(a['H'])/spot, [1., -1., 0.]]
    faces = np.r_[h, -h]
    sq, cross, ratio = (1, 7, 6)
    sigma = np.sqrt(target[sq])
    norm = np.array([target[sq], sigma, target[ratio]])
    d = (g[:, [sq, cross, ratio]]-g[:, :1]*target[[sq, cross, ratio]])/norm
    excess = d.T/spot
    n = len(spot)
    equality = np.c_[np.vstack([np.ones(n), excess]), np.zeros(4)]
    rhs = np.r_[1., 0., 0., 0.]

    def price(cap):
        A = np.c_[faces, -np.ones(6)]
        s = linprog(np.r_[np.zeros(n+1), 1.], A, np.zeros(6), np.c_[equality, np.zeros(4)],
                    rhs, bounds=[(0., None)]*n+[(0., cap), (0., None)], **LP)
        return s

    def lock(limit):
        return linprog(np.r_[np.zeros(n), 1.], faces, np.full(6, limit), equality, rhs, **LP)

    def cost(cap, limit):
        # Back to the simplex of centered price variation, x is now scaled
        # by the total announcement variance of the selected news.
        v = spot/g[:, 0]
        M = np.c_[faces[:, :-1]*v-limit*v, faces[:, -1], np.zeros(6)]
        B = np.vstack([excess*v, -excess*v])
        A = np.r_[M, np.c_[B, np.zeros(6), -np.ones(6)]]
        if cap is not None:
            A = np.vstack([A, np.r_[-cap*v, 1., 0.]])
        return linprog(np.r_[np.zeros(n+1), 1.], A, np.zeros(len(A)),
                       np.r_[np.ones(n), 0., 0.][None], np.ones(1), **LP)
    return price, lock, cost


class Embedded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = e.validate(read(e.OUT))
        cls.parent = read(e.ff.OUT)
        cls.stock, cls.source, cls.limits = e.ff.sources()

    def test_same_invoice_and_zero_sum(self):
        for key, case in self.summary['cases'].items():
            anchor = case['anchor']
            m = e.ff.fr.fa.Materials(*e.ff.fr.CASES[key])
            self.assertAlmostEqual(anchor['q'], m.c0.q)
            self.assertAlmostEqual(anchor['due'], m.c0.commitment)
            self.assertAlmostEqual(anchor['made'], m.c0.commitment*m.e/m.loss)
            self.assertAlmostEqual(anchor['toll'], m.tau)
            limit = m.p.beta*m.c0.next_bonds[3]/(m.p.collateral_bar*m.c0.spot*m.c0.q)
            self.assertAlmostEqual(anchor['collateral_limit'], limit)
            eligible = e.caps(anchor)
            fresh = (1.-m.e)*m.c0.commitment/m.c0.q
            self.assertAlmostEqual(eligible['fresh'], fresh)
            self.assertAlmostEqual(eligible['own'], (1.-m.tau)*fresh)
            for w in case['windows'].values():
                for name in ('own', 'fresh', 'none'):
                    if name not in w['exchange']:
                        continue
                    z = w['exchange'][name]
                    self.assertLessEqual(z['embedded'], eligible[name]+1.e-10)
                    for p, fee in ((.1, .04), (2., -.03), (.5, .09)):
                        q = z['embedded']
                        f = m.c0.forward
                        floating = (p+m.tau*fee)*fresh
                        fixed = (p+m.tau*fee)*(fresh-q)+(f+m.tau*fee)*q
                        def payments(bill, book):
                            return np.array([bill, -bill, 0.])+(p-f)*np.array(book)
                        old = payments(floating, z['total'])
                        actual = payments(fixed, z['exchange'])
                        np.testing.assert_allclose(actual, old, rtol=0., atol=1.e-12)
                        self.assertAlmostEqual(actual.sum(), 0.)

    def test_explicit_reoptimization(self):
        total, exact, inverse = 0, 0, 0
        for key, case in self.summary['cases'].items():
            for w, rec in case['windows'].items():
                g = np.array(self.source['cases'][key]['windows'][w]['moments'])
                t = np.array(self.stock['sessions'][w]['common_last'][-1])
                price, lock, cost = explicit(self.parent['cases'][key], t, g)
                for label, cap in e.caps(case['anchor']).items():
                    fit = cost(cap, self.limits['median'])
                    self.assertTrue(fit.success, fit.message)
                    self.assertAlmostEqual(fit.fun, rec['error'][label]['value'], places=7)
                    total += 1
                    if not rec['exchange']:
                        continue
                    check = price(cap)
                    self.assertTrue(check.success, check.message)
                    self.assertAlmostEqual(check.fun, rec['exchange'][label]['value'], places=7)
                    exact += 1
                for label, answer in rec['lock'].items():
                    inverse += 1
                    sol = lock(self.limits[label])
                    if answer is None:
                        self.assertEqual(sol.status, 2)
                    else:
                        self.assertTrue(sol.success, sol.message)
                        self.assertAlmostEqual(sol.fun, answer['value'], places=7)
        self.assertEqual((total, exact, inverse), (192, 18, 9))

    def test_minimum_and_sensitivity(self):
        z = self.summary['cases'][TARGET]['windows']['extended']
        self.assertAlmostEqual(z['exchange']['output']['value'], 1.1999356577, places=7)
        self.assertAlmostEqual(z['exchange']['fresh']['value'], 1.9021597999, places=7)
        self.assertAlmostEqual(z['lock']['median']['value'], 1.4723512512, places=7)
        self.assertLess(z['error']['own']['value'], .05)
        self.assertGreater(z['error']['none']['value'], .05)
        self.assertGreater(z['error']['output']['value'], .01)
        self.assertGreater(z['lock']['min']['value'], 2.9)

    def test_changed_sign_detected(self):
        item = copy.deepcopy(self.summary)
        x = item['cases'][TARGET]['windows']['extended']['exchange']['fresh']
        x['exchange'][1] += 2*x['embedded']
        with self.assertRaises(ValueError):
            e.validate(item)


if __name__ == '__main__':
    unittest.main()

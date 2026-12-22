"""Finite-window return shifts, independent of the private price panel."""
from itertools import product
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import feed_shift as sh
from scripts.lc_evidence.record import read

qa = sh.qa
close = np.testing.assert_allclose


def table(x, y):
    """All histories have equal weights; remove each history's own time average first."""
    return float(np.mean(((x-x.mean(1, keepdims=True))*(y-y.mean(1, keepdims=True))).sum(1)/(x.shape[1]-1)))


class Shift(TestCase):
    def test_projector(self):
        for n in (2, 3, 7, 11, 15, 20):
            d = np.arange(n-1, 0, -1)
            gram = np.diag(d)-np.minimum.outer(d, d)/n
            value = (d @ np.linalg.solve(gram, d))/(n*n*(n-1))
            close(sh.envelope(n)**2, value, rtol=0., atol=1.e-14)
        with self.assertRaises(ValueError):
            sh.envelope(1)

    def test_complete_sign_cube(self):
        # All 256 iid histories from a deterministic start, current dates 2:7.
        n = 5
        h = np.array([.7, -.35, .17, .13, .55, -.22, .15, .23])
        eps = np.array(list(product((-1., 1.), repeat=len(h))))
        path = np.array([np.convolve(z, h)[:len(h)] for z in eps])
        l, p, f = (path[:, i:i+n] for i in (1, 2, 3))
        b = f - h[0]*eps[:, 3:8]
        # A single history can lie outside a necessary condition for expected sample products.
        self.assertTrue(np.any(f.var(1)-l.var(1) > b.var(1)))
        pp, bb, ff, ll = [table(x, x) for x in (p, b, f, l)]
        fb = table(f, b)
        close(ff-pp, np.var(h[3:8], ddof=1), atol=1.e-14)
        close(pp-ll, np.var(h[2:7], ddof=1), atol=1.e-14)
        close(ff+bb-2*fb, h[0]**2, atol=1.e-14)
        correction = sum((n-1-j)*h[j+1]*h[0] for j in range(n-1))/(n*(n-1))
        close(bb-fb, correction, atol=1.e-14)
        row = np.zeros(15)
        row[[qa.P, qa.B, qa.F, qa.L, qa.FB]] = pp, bb, ff, ll, fb
        r = sh.measure(row, n)
        self.assertTrue(r['nondecreasing'] and r['within_two'] and r['within_one'])
        self.assertLessEqual(r['ratio'], sh.envelope(n))
        self.assertGreaterEqual(r['corr'], r['corr_lower'])

    def test_two_replacements_and_units(self):
        returns = np.array([.08, .04, -.04, -.08, .07, .22, -.15])
        n = len(returns)-2
        paired, detail = sh.endpoints(returns)
        shifted, extra = sh.endpoints(returns*3.5-1.)
        close(list(paired.values()), list(shifted.values()), atol=1.e-14)
        close(detail, extra, atol=1.e-14)
        l, p, f = [np.var(returns[j:j+n], ddof=1) for j in range(3)]
        close(paired['entering']-paired['leaving'], (f-l)/p, atol=1.e-14)
        close([y-x for x, y in detail], [(p-l)/p, (f-p)/p], atol=1.e-14)
        self.assertGreater(paired['entering_fraction'], paired['leaving_fraction'])

    def test_rank_one_linked_support(self):
        # E = e e', B-H = sym(a e'), D = B-F+P. Check the exact maximizing direction.
        rng = np.random.default_rng(17)
        e = rng.normal(size=3)
        a = .03*rng.normal(size=3)
        b = rng.normal(size=(3, 3))
        B = b @ b.T + np.eye(3)
        D = B-.1*np.eye(3)
        S = .5*(np.outer(a,e)+np.outer(e,a))
        F = B + np.outer(e,e) - 2*S
        H = B-S
        forms = np.zeros((1, 15, 3, 3))
        forms[0, [qa.B, qa.P, qa.F, qa.FB]] = [B, F-.1*np.eye(3), F, H]
        v = np.linalg.solve(D, a)
        score = abs(v@S@v)/np.sqrt((v@D@v)*(v@(F+B-2*H)@v))
        close(sh.maximum_linked(forms), score, atol=1.e-13)
        forms[0, qa.F] += np.eye(3)*.1
        with self.assertRaises(ValueError):
            sh.maximum_linked(forms)

    def test_public_sessions_and_support(self):
        v = sh.validate(read(sh.OUT))
        self.assertEqual(v['windows']['short']['entering'], ['2025-04', '2025-05'])
        self.assertEqual(v['windows']['extended']['entering'], ['2025-08', '2025-09'])
        for w, r in v['windows'].items():
            self.assertEqual(r['leaving'], ['2024-05', '2024-06'])
            self.assertEqual(len(r['slots']), 10)
            self.assertEqual(sum(t['within_two'] for t in r['slots']), 10 if w == 'short' else 0)
            self.assertGreater(r['slots'][-1]['corr_lower'], r['slots'][-1]['corr'])
            self.assertEqual(r['verification']['columns'], 16*99)
            self.assertEqual(r['verification']['triples'], 16*16)
            self.assertLess(r['verification']['maximum'], r['bound'])
            self.assertLess(r['verification']['linked'], r['bound'])

"""Small independent checks. Actual archived responses and market series stay local."""
from itertools import product
import unittest

import numpy as np
from scipy.linalg import eigh

from scripts.lc_evidence import line_aligned as la
from scripts.lc_evidence.record import read


class LineAligned(unittest.TestCase):
    def test_shared_endpoints(self):
        rng = np.random.default_rng(816)
        lo = rng.normal(size=7)
        hi = lo+rng.uniform(.03, .2, 7)
        p = rng.normal(size=6)
        paths = np.array(list(product(*zip(lo, hi))))
        scores = [np.cov(p, np.diff(r))[0,1]/np.std(p, ddof=1) for r in paths]
        np.testing.assert_allclose(la.linear(p, lo, hi), [min(scores), max(scores)], atol=1.e-12)
        brute = np.std(np.diff(paths), axis=1).max()
        self.assertAlmostEqual(np.std(np.diff(la.upper_path(lo, hi))), brute, places=11)

    def test_joint_and_separate_variance_ranges(self):
        rng = np.random.default_rng(816)
        q = rng.normal(size=9)
        c = rng.normal(size=9)*.2
        sd = lambda z: np.std(np.diff(z))/np.std(np.diff(q))
        box = q-.0001, q+.0001, c-.05, c+.05, q, c-.05, c+.05
        label, x, _ = la.joint(box, sd(c), sd(q-c))
        self.assertEqual(label, 'attained')
        self.assertTrue(np.all(abs(x-c) <= .05+1.e-12))
        self.assertAlmostEqual(sd(x), sd(c))
        self.assertAlmostEqual(sd(q-x), sd(q-c))
        # Both high moments can be realized separately, but not on one path.
        k = sd(c+.05*np.sign(c))
        r = sd(q-c+.05*np.sign(q-c))
        self.assertTrue(abs(1-k) < r < 1+k)
        label, _, cut = la.joint(box, k, r)
        self.assertEqual(label, 'excluded')
        self.assertGreater(cut['implied'], cut['allowed'][1])

    def test_paths_and_date_masks(self):
        rng = np.random.default_rng(6254)
        x = rng.normal(size=(8, 27, 9, 3))
        top, _, fixed = la.pencils(x)
        for j, (_, mask) in enumerate(la.masks()):
            H = x[:4,mask]
            p,l,q,k = (H-H.mean(axis=1, keepdims=True)).reshape(4,-1,3)
            A = .5*(p.T@l+l.T@p)-.1*(p.T@p+k.T@k)
            B = q.T@q
            self.assertAlmostEqual(top[j], eigh(A, B, eigvals_only=True)[-1], places=11)
            if not j:
                self.assertAlmostEqual(fixed, np.trace(A)/np.trace(B), places=11)
            # Any given PSD, including rank deficient, obeys this bound.
            F = rng.normal(size=(3,2))
            self.assertLessEqual(np.trace(F.T@A@F)/np.trace(F.T@B@F), top[j]+1.e-10)

    def test_support_when_dropping_one_date(self):
        rng = np.random.default_rng(793)
        q, k = rng.normal(size=(2, 28))
        box = q-.03,q+.03,k-.02,k+.02,q,k-.01,k+.01
        for _, mask in la.masks():
            (low, high), ceiling = la.support(box, mask)
            for _ in range(5):
                y = q+rng.uniform(-.03,.03,28)
                z = k+rng.uniform(-.02,.02,28)
                s = np.std(np.diff(y)[mask],ddof=1)
                self.assertTrue(low-1.e-10 <= s <= high+1.e-10)
                self.assertLessEqual(np.std(np.diff(z)[mask], ddof=1), ceiling+1.e-10)

    def test_public_results(self):
        v = la.validate(read(la.OUT))
        self.assertEqual([v['all'][k] for k in ('n','both','raw_fail')], [288,146,4608])
        a, b = v['scenarios'][2], v['scenarios'][-1]
        self.assertEqual([a['px'], a['pt']], la.PLAN['main'])
        self.assertEqual(a['attained'], [105,117,118,119,129,130,131,143])
        self.assertEqual([z['id'] for z in b['excluded']], [246,248])
        self.assertEqual(len(b['attained']), 34)
        self.assertLess(b['reached']['now_R'][1], b['target']['now_R'][0])
        self.assertGreater(a['target']['P'][0], v['all']['bounds']['bound_diag_price_max'][1])
        self.assertGreater(a['target']['Q_sd'][0], v['all']['bounds']['sign_sd_Q_cap'][1])
        s = v['restriction']
        self.assertEqual(len(s['full']), 18)
        self.assertTrue(all(x['gap'] > .05 for x in s['full']))
        self.assertTrue(any(x['gap'] < 0 for x in s['sweep']))
        self.assertEqual(s['windows'][4]['separate'], 26)


if __name__ == '__main__':
    unittest.main()

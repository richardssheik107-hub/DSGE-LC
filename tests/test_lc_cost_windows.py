"""Independent checks for the dated inequality on small examples."""
import unittest
import numpy as np
from scipy.linalg import eigvalsh
from scripts.lc_evidence import cost_windows as w


class ClockTests(unittest.TestCase):
    def test_matched_drop_does_not_reset_history(self):
        rng = np.random.default_rng(876)
        x = rng.normal(size=(4,27,64,3))
        h = w.flags()
        top = w.bounds(x,h)
        self.assertEqual(len(h),58)
        for j,flag in enumerate(h):
            masked = x[:,flag.astype(bool)]
            g = w.cf.forms(masked)
            num = g[2]+.175*g[4]-.12*g[0]-.18*g[1]
            self.assertAlmostEqual(top[j],eigvalsh(num,g[5])[-1],11)

    def test_projected_floor_outer_bound(self):
        rng = np.random.default_rng(40)
        q,k = np.cumsum(rng.normal(size=(2,28)),axis=1)
        ledger = np.array([q-.001,q+.002,k-.01,k+.01,q])
        p,l = rng.normal(size=(2,27))
        for sel in w.flags()[[0,3,16,27,36,46,57]].astype(bool):
            low,gross,b = w.support(ledger,sel,(p,l))
            for _ in range(6):
                a = np.diff(rng.uniform(ledger[0],ledger[1]))[sel]
                c = np.diff(rng.uniform(ledger[2],ledger[3]))[sel]
                mat = np.cov([p[sel],l[sel],a,c])
                actual = (mat[0,1]+.175*mat[1,2]-.12*mat[0,0])/mat[2,2]
                self.assertGreaterEqual(actual,gross-1e-11)
                self.assertLessEqual(np.std(c)/np.std(a),b+1.e-11)
                self.assertGreaterEqual(actual-.18*mat[3,3]/mat[2,2],low-1.e-11)

    def test_singularity(self):
        with self.assertRaisesRegex(ValueError,'Output variance'):
            w.bounds(np.zeros((4,27,64,3)),w.flags())

    def test_published(self):
        v = w.validate(w.read(w.OUT))
        self.assertEqual(v['all']['full']['positive'],18)
        self.assertEqual(v['monthly']['drop']['positive'],27)
        self.assertLess(v['last']['drop']['low'],0.)
        self.assertEqual(v['all']['drop']['n'],486)
        v['full'][0]['gap'] = -100
        with self.assertRaises(ValueError):
            w.validate(v)

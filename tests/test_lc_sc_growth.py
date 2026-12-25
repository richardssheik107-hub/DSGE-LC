import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

from scripts.lc_evidence import sc_growth as g


class Growth(unittest.TestCase):
    def test_certificate(self):
        g.validate(g.read(g.OUT))

    def test_exact_month_boxes(self):
        q = np.array([5.,7.,8.,6.,9.,11.])
        days = np.array([31.,29.,31.,30.,31.,30.])
        D = np.array([12.,13.,12.,14.,14.,15.])
        bands = np.array([D-1,D,D+1])
        r = np.array([1.,2.,-1.,-3.])
        ix = np.array([0,1,3,4])
        v = g.decompose(q,days,bands,r,ix)
        x = r-r.mean()
        y = np.diff(np.log(q))[ix]
        c = [x@np.diff(np.log(t))[ix]/np.linalg.norm(x)/np.linalg.norm(y-y.mean())
             for t in itertools.product(*bands[[0,2]].T)]
        np.testing.assert_allclose(v[[7,8]],[min(c),max(c)],rtol=0.,atol=1.e-12)
        self.assertAlmostEqual(v[6],np.corrcoef(r,np.diff(np.log(q/days))[ix])[0,1])

    def test_clock_and_days(self):
        y,x = g.alignment(20,1)
        np.testing.assert_array_equal(y,x+1)
        self.assertEqual((x[0],y[-1]),(0,19))
        p,t = g.alignment(20,-1)
        np.testing.assert_array_equal(t,y)
        np.testing.assert_array_equal(p,x)
        rr = g.read(g.OUT)
        self.assertTrue(all(v['growth']['days']==1. for v in rr['cases']))

    def test_reject_missing_clock(self):
        v = g.read(g.OUT)
        v['cases'][0]['panel']['P']['combinations'] -= 1
        with self.assertRaises(ValueError):
            g.validate(v)


if __name__=='__main__':
    if '--local' in sys.argv:
        base,night,archive,out = map(Path,sys.argv[2:])
        actual = g.run(base,night,archive,out)
        if actual!=g.read(g.OUT):
            raise ValueError('Replay mismatch')
    else:
        unittest.main()

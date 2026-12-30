import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_weight as w


class Weight(unittest.TestCase):
    def test_origin(self):
        self.assertEqual(w.h(.5,1.,1.,1.),0.)
        for b in (.7,1.,1.3):
            lo,hi = w.envelope(b,[.9,1.2],[.95,1.2],[1.,1.1])
            self.assertLessEqual(lo,0.)
            self.assertGreaterEqual(hi,0.)

    def test_edges(self):
        for b in (.65,.82,.92,1.,1.15):
            for T in ([0.,.5],[.6,.9],[.96,1.08]):
                V,X = [.72,1.15],[.87,1.08]
                lower,upper = w.envelope(b,V,T,X)
                a,c = w.second(b,V,T,X)
                self.assertLessEqual(a,lower+w.E)
                self.assertGreaterEqual(c,upper-w.E)
                r,t = np.meshgrid(np.linspace(*V,50),np.linspace(*T,50))
                for u in X:
                    z = w.h(b,r,t,u)
                    self.assertTrue((z>=lower-w.E).all() and (z<=upper+w.E).all())

    def test_zero_intercept_and_positive_domains(self):
        self.assertAlmostEqual(w.h(.7,.8,0.,.4),.3)
        with self.assertRaises(ValueError):
            w.envelope(.7,[.9,1.],[0.,1.],[0.,1.])

    def test_release(self):
        w.verify(w.read(w.PUBLIC))

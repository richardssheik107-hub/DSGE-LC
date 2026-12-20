import unittest
import numpy as np
from itertools import product
from copy import deepcopy

from scripts.lc_evidence import operating_report as rep
from scripts.lc_evidence.record import read
ir = rep.ir


class ResponseTests(unittest.TestCase):
    def test_integration_over_shocks_and_tapes(self):
        eps = np.array(list(product([-1.,1.],repeat=4)))
        tape = np.array([[0.,1.],[0.,3.],[0.,5.]])
        y = 5.+eps[:,0][None,None,:,None]*tape[:,:,None,None]+eps[:,1][None,None,:,None]
        a,b,d,s = ir.integrate(y,eps,0)
        np.testing.assert_allclose((a+b)/2.,5.)
        np.testing.assert_allclose(d[:,0],[0.,3.])
        np.testing.assert_allclose(s[:,0],[0.,2./np.sqrt(3)])
        np.testing.assert_allclose(ir.integrate(y,eps,1)[2],1.)

    def test_seed(self):
        h = ir.tapes()
        self.assertEqual(h.shape,(16,60))
        self.assertEqual(set(h.ravel()),set(range(16)))
        np.testing.assert_array_equal(h,np.random.default_rng(202612205901).integers(16,size=(16,60)))

    def test_changed_impact_fails(self):
        eps = np.array(list(product([-1.,1.],repeat=4)))
        y = np.ones((4,2,16,1))
        y[2,0,0] += 1.
        with self.assertRaises(ValueError):
            ir.integrate(y,eps,0)

    def test_entire_archive(self):
        v = rep.validate(read(ir.OUT))
        for name,r in v['reports'].items():
            for s in r['states']:
                if not s['complete']:
                    self.assertNotIn('response',s)
                    continue
                for u in s['response'].values():
                    self.assertAlmostEqual(u['expected']['impact']-u['forward']['impact'],u['risk']['impact'])
                    self.assertAlmostEqual(u['spot']['impact']+u['basis']['impact'],u['forward']['impact'])
                    self.assertAlmostEqual(u['physical']['impact'],sum(u[k]['impact'] for k in
                                           ['inv','earmarked','client']))
                    self.assertAlmostEqual(u['own']['impact']+u['toll']['impact'],u['q']['impact'])
        bad = deepcopy(v)
        bad['reports']['O114']['states'][0]['requested'] -= 1
        with self.assertRaises(ValueError):
            rep.validate(bad)

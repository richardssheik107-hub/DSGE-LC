import unittest
from copy import deepcopy

import numpy as np
from scripts.lc_evidence import live_news_channels as n


class News(unittest.TestCase):
    def test_equal_node_mass(self):
        rng = np.random.default_rng(461)
        a = rng.normal(size=(3,8,5))
        w = np.array([.1,.6,.3])
        out = n.expansion(a,w,np.broadcast_to(w[:,None]/8.,(3,8)))
        np.testing.assert_allclose(out[2:8],0.,atol=1.e-15)
        np.testing.assert_allclose(out[8],out[0])

    def test_demand_only(self):
        signs = n.c.sc.mix.ORDER[1::2,0]
        a = np.stack([signs,2*signs])[:,:,None]
        out = n.expansion(a,np.array([.5,.5]),np.array([.8,.2])[:,None]*(1.+.5*signs)/8.)
        np.testing.assert_allclose(out[:,0],[0.,.6,.6,0.,.6,0.,0.,0.,.75],atol=1.e-15)

    def test_projection(self):
        z = np.arange(5.)
        a = np.stack([z,4*z+2.],axis=1)
        np.testing.assert_allclose(n.projections(a,z,True),[1.,4.])
        np.testing.assert_allclose(n.projections(a,z,False),[1.,4.+2./3.])

    def test_summary(self):
        r = deepcopy(n.validate(n.read(n.OUT)))
        r['slopes']['full_origin']['lo'][0][0] = 500.
        with self.assertRaises(ValueError):
            n.validate(r)

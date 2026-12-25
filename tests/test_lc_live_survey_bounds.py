import unittest
from copy import deepcopy

import numpy as np
from scripts.lc_evidence import live_survey_bounds as s


class Bounds(unittest.TestCase):
    def test_minorant(self):
        rng = np.random.default_rng(460)
        y = rng.normal(size=(3,8))
        d,x = rng.normal(size=(2,3,5,8))
        eye = np.eye(5)
        v,w = rng.dirichlet(np.ones(5),size=2)
        lo,hi = .2,.8
        t = s.coefficients((y,d,x),eye,lo,hi,v)
        h = s.coefficients((y,d,x),eye,lo,hi)
        for z in [v,w]:
            i,j = np.triu_indices(len(z))
            mass = (1.+(i!=j))*z[i]*z[j]
            for k,a in enumerate([lo,hi]):
                weights = np.eye(2)[k,:,None]*mass
                expected = s.m.direct(y,d,x,z,a)/a
                np.testing.assert_allclose(h@weights.ravel(),expected)
                gap = a*np.sum(((z-v)@(d+x))**2,axis=1)/(y*y).sum(1)
                np.testing.assert_allclose(t@weights.ravel(),expected-gap,atol=1.e-12)

    def test_supporting_plane(self):
        # d has opposite signs across vertices. The raw pair alone is negative.
        r = np.ones((2,1))
        d = np.array([[[-2.],[1.]],[[1.],[-2.]]])
        data = r,d,np.zeros_like(d)
        proof = dict(planes=[[.5,.5]],dual=[0.,0.,.5,.5])
        s.verify(data,True,'excluded',proof)
        with self.assertRaises(ValueError):
            s.verify(data,True,'excluded',dict(planes=[],dual=[.5,.5]))
        s.verify(data,True,'excluded',dict(split='alpha',left=proof,right=proof))

    def test_simplex_split(self):
        a,b = s.partition([0,1],np.eye(3),0.,1.)
        np.testing.assert_allclose(a[0][0],b[0][1])
        np.testing.assert_allclose(a[0].sum(1),1.)
        np.testing.assert_allclose(b[0].sum(1),1.)

    def test_ledger(self):
        r = deepcopy(s.validate(s.read(s.OUT)))
        r['revised'][0] -= 1
        with self.assertRaises(ValueError):
            s.validate(r)

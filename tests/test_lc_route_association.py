"""Use least squares, the original state recursion and explicit signed differences."""
import unittest

import numpy as np

from scripts.lc_evidence import route_association as ra
from scripts.lc_evidence.record import read


def direct(z,d,targets,s):
    good = np.ones((3,len(z),len(d)),dtype=bool)
    for w,(lo,hi) in ra.qa.PERIODS.items():
        ref = targets[w]
        span = hi-lo
        for i,v in enumerate(z[:,lo-1:hi]):
            p,q = np.diff(v[:,:2],axis=0).T
            b = v[1:,4]-v[1:,0]
            y = np.diff(v[:,11]-v[:,10]) + s*d[:,:span]
            y -= y.mean(1,keepdims=True)
            sd = np.linalg.norm(y,axis=1)
            good[0,i] &= sd>=ref[10]/ref[11]*np.linalg.norm(b-b.mean())
            for j,col in enumerate((p,q),1):
                x = col-col.mean()
                good[j,i] &= np.sign(ref[5+j])*(y@x)>=abs(ref[5+j])*sd*np.linalg.norm(x)
    return np.logical_and.accumulate(good,axis=0).sum(2).T


class TestRouteAssociation(unittest.TestCase):
    def test_evidence(self):
        v = ra.validate(read(ra.OUT))
        self.assertEqual(v['counts'][2],0)
        self.assertEqual(v['counts'][5],1)
        for w,market in v['market'].items():
            self.assertGreater(market[1],max(g[w][1][2] for g in v['cases'].values()))
            self.assertAlmostEqual(market[0]**2,market[1]**2+market[2]**2)

    def test_projection(self):
        z = np.exp(np.random.default_rng(1771).normal(size=(12,69,13)))
        for w,(lo,hi) in ra.qa.PERIODS.items():
            x = ra.components(ra.pc.profiles(z,w,'physical')[0])
            for a,stats in zip(np.log(z[:,lo-1:hi]),x,strict=True):
                r = np.diff(a[:,11]-a[:,10])
                b = a[1:,4]-a[1:,0]
                mat = np.column_stack([np.ones(hi-lo),np.diff(a[:,:2],axis=0)])
                fit = mat@np.linalg.lstsq(mat,r,rcond=None)[0]
                np.testing.assert_allclose(np.std([r,fit,r-fit],axis=1)/b.std(),stats[:3],atol=1.e-12)

    def test_linear_replay(self):
        v = read(ra.OUT)
        a = ra.fr.fa.Access(*ra.fr.CASES[ra.KEY])
        z = ra.original(v['slope'])[[0,223]]
        signs = a.m.eps[ra.pc.wr.wr.tape().reshape(-1,69)[[0,223]]]
        x = np.zeros((2,a.m.ns))
        for t in range(69):
            x[:,:4] += signs[:,t]*a.m.p.shock_scales/a.m.scale[:4]
            y = np.column_stack([x,x@a.G.T,np.zeros((2,2))])@a.J['obs'].T
            np.testing.assert_allclose(y[:,:13],z[:,t],atol=2.e-12,rtol=0.)
            x = x@a.T.T
        d = ra.signs()
        targets = {w:a['monthly'] for w,a in ra.pc.targets().items()}
        count = ra.tally(z,d,targets,v['slope'])
        expected = np.column_stack([direct(z,d,targets,v['slope']*s) for s in ra.PLAN['fixed']])
        np.testing.assert_array_equal(count[:,:6],expected)
        self.assertEqual(expected[1,5],1)
        for w,(lo,hi) in ra.qa.PERIODS.items():
            extra = np.mean(np.var(v['slope']*d[:,:hi-lo],axis=1,ddof=1))
            self.assertAlmostEqual(v['required'][w]['increment'],extra,places=12)


if __name__=='__main__':
    unittest.main()

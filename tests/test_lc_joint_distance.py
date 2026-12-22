"""Independent calendars, shrinkage, tied ranks and archive consistency."""
import unittest

import numpy as np

from scripts.lc_evidence import joint_distance as jd


class Distance(unittest.TestCase):
    def test_direct_linear_histories(self):
        rng=np.random.default_rng(1223)
        g=rng.normal(0,.001,size=(69,16,4))
        tape=jd.draw(19,617)
        batch=jd.simulate(g,tape)
        for key,(lo,hi) in jd.PLAN['calendar'].items():
            for i,x in enumerate(tape):
                v=np.zeros((69,13))
                for j in range(len(v)):
                    for age in range(j+1):
                        v[j]+=g[age,:13]@x[j-age]
                z=jd.pc.table(v[None,:,:],[lo,hi])[0]
                a=[z['cor'][k] for k in jd.PLAN['features'][:8]]
                a.extend([np.log(z['sd'][k]/z['sd'][0]) for k in [1,2,5,3]])
                np.testing.assert_allclose(batch[key][i],a,rtol=0.,atol=1.e-12)

    def test_rank_and_shrink(self):
        y=jd.rank(np.array([3.,2.,1.,2.]),2.)
        self.assertEqual((y['count'],y['half'],y['plus_one']),(3,2,.8))
        rng=np.random.default_rng(923)
        a=rng.normal(size=(79,12))
        # A deliberately rank-deficient fit, invertible only with regularization.
        a[:,1]=-a[:,0]
        b=rng.normal(size=(52,12))
        x=rng.normal(size=12)
        stats=jd.score(a,b,x)['groups']
        for key,cols in jd.PLAN['groups'].items():
            cov=np.cov(a[:,cols].T)
            shift=a[:,cols].mean(0)
            for ridge,z in zip(jd.RIDGE,stats[key]['ridges'],strict=True):
                mat=(1.-ridge)*cov+ridge*np.diag(np.diag(cov))
                def dist(t):
                    c=t[cols]-shift
                    return c@np.linalg.solve(mat,c)
                self.assertAlmostEqual(dist(x),z['value'],places=9)
                self.assertEqual(sum(dist(y)>=dist(x) for y in b),z['count'])

    def test_no_scale_leakage(self):
        z=np.random.default_rng(233).normal(size=(11,7,15))
        target=jd.features(z)
        np.testing.assert_allclose(jd.features(3*z),target,atol=1.e-13)
        z[:,2]*=4.
        target[:,9]+=np.log(4.)
        np.testing.assert_allclose(jd.features(z),target,atol=1.e-13)
        z[0,1]=0.
        with self.assertRaises(ValueError):
            jd.features(z)

    def test_complete(self):
        v=jd.validate(jd.read(jd.OUT))
        self.assertEqual(sum(map(len,v['cases'].values())),68)
        self.assertEqual(len(list(jd.flat(v))),68*4*5*4)
        v['cases']['p'].pop('same_all')
        with self.assertRaises(ValueError):
            jd.validate(v)

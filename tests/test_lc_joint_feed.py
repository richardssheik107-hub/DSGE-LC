import unittest

import numpy as np

from scripts.lc_evidence import joint_dates as jd, joint_feed as j


class TestJointFeed(unittest.TestCase):
    def test_preloading_and_capacity(self):
        # Period one surplus can be put in WIP; the rest has to survive in inventory.
        q,m,d,w,u=map(np.array,[[15.,5.],[1.,1.],[10.,10.],[0.,3.],[0.,2.,0.]])
        a=j.solve(q,m,d,w,u,.5)[0]
        self.assertAlmostEqual(a['bound'],1.)
        self.assertEqual(a['first'],1)
        u[1]=0
        self.assertAlmostEqual(j.solve(q,m,d,w,u,.5)[0]['bound'],2.)
        w[1]=0
        self.assertAlmostEqual(j.solve(q,m,d,w,u,.5)[0]['bound'],5.)
        self.assertEqual(jd.backwards(q,m,d,w,.5,0)[0].tolist(),[10.,10.,0.])

    def test_reverse(self):
        rng=np.random.default_rng(771147)
        for n in [1,4,9,26]:
            for a in [.80,.99,1]:
                for _ in range(3):
                    q=rng.uniform(3,16,n)
                    m=rng.uniform(1,3,n)
                    d=rng.uniform(6,12,n)
                    w=rng.uniform(0,.5,n)*d
                    u=rng.uniform(0,5,n+1)
                    u[rng.choice(n)]=0
                    z,_=j.solve(q,m,d,w,u,a)
                    r=z['bound']
                    self.assertLess(max(jd.backwards(q,m,d,w,a,r)[0]-u),1e-6)
                    if r>1e-5:
                        self.assertGreater(max(jd.backwards(q,m,d,w,a,r-1e-5)[0]-u),0)

    def test_missing_is_free(self):
        v={'b':{'P':12.,'Fmax':None},'c':{'P':12.,'Fmax':8.}}
        cut=j.screen(v,1.,1.,['a','b','c'])
        self.assertEqual(cut.tolist(),[0.,0.,2000.])
        self.assertFalse((cut>2000.).any())
        self.assertEqual(jd.envelope(v['b'],{}, {},[]),[])

    def test_issued(self):
        m=j.validate(j.read(j.OUT))
        z=jd.validate(j.read(jd.OUT))
        self.assertEqual(len(m['counts']),18)
        self.assertEqual(z['survey_date_matches']['survey'],26)
        self.assertTrue(all(r['pass_closed']==(r['multiplier']<=jd.TOL) for r in z['primary']))
        self.assertTrue(all(r['depth'] in jd.PLAN['windows'] for r in z['primary']))

"""Portable checks of the pressure audit. No draw or retraining."""
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from multiprocessing import get_context
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import suffix_stress as study
from scripts.lc_evidence.record import read

sm=study.sm


def isolated_lp(function,*args):
    # HiGHS keeps a process-wide scheduler. A previous default-thread solve
    # conflicts with this audit's one-thread command. Match its fresh CLI process.
    with ProcessPoolExecutor(max_workers=1,mp_context=get_context('spawn')) as pool:
        return pool.submit(function,*args).result()


class Stress(unittest.TestCase):
    def test_timing(self):
        names=list(study.names())
        self.assertEqual(len(names),112)
        self.assertEqual(len({tag for _,_,tag,_ in names}),112)
        for arm,k,_,tape in names:
            self.assertTrue(np.all(tape[0]==k))
            self.assertTrue(np.all(tape[1,:34]==k))
            self.assertTrue(np.all(tape[1,34:]==15-k))
            suffix=tape[:,2:]
            self.assertEqual(suffix.shape,(2,66))
            self.assertEqual(np.flatnonzero(suffix[0]!=suffix[1])[0]+study.LAG,35)

    def test_repeated_failures(self):
        # Adjacent failures share predecessor and matched control records.
        sample=study.workload([(2,4,0,55),(2,4,0,56),(3,4,0,55)])
        self.assertEqual(len(sample),8)
        self.assertEqual(sample[2,4,0,54],'before')
        self.assertEqual(sample[2,4,0,55],'failure')
        self.assertEqual(sample[0,4,0,56],'zero')

    def test_joint_separation(self):
        # All pairwise projections fit. Full 3-D hull requires x+y+z<=1.
        nodes=np.vstack([np.eye(3),np.zeros(3)])
        x=np.full(3,.45)
        metric=sm.projection(nodes,x[None])[0]
        self.assertLess(metric['pair_gap'],0.)
        u=isolated_lp(sm.separator,nodes,x)
        self.assertIsNotNone(u)
        self.assertGreater(x@u-np.max(nodes@u),.1)
        self.assertIsNone(isolated_lp(sm.separator,nodes,np.full(3,.25)))

    def test_screen_witness(self):
        n=len(sm.COORDS)
        points=np.zeros((2,17,n))
        points[0,0,:2]=.9
        points[0,1,:2]=.8
        panel=np.vstack([np.eye(n),np.zeros(n)])
        score,planes=isolated_lp(sm.screen,panel,points)
        self.assertGreater(score[0]['pair_gap'],.4)
        self.assertEqual(score[0]['children'],1)
        self.assertEqual(score[1]['children'],0)
        for r in planes:
            self.assertAlmostEqual(np.max(panel@np.array(r['normal'])),r['support'])

    def test_fraction_replication(self):
        p=SimpleNamespace(beta=.99,gamma=[1,2],nu_q=2,depreciation=.03,alpha_q=.8,
                          ramp_weights=[.45,.8],congestion=.05)
        x=SimpleNamespace(mature=.65,ramp=[.015,.03])
        c=SimpleNamespace(q=.21,gross_rate=1.01,capacity_multiplier=0.,debt_multipliers=[0.,0.],
            consumption=[1.,.0011],wm=.39,wz=[.42,.43],wb=[.405,.4],investment=.027)
        future=[SimpleNamespace(wm=.4+j*.001,wz=[.42+j*.001,.4-j*.002],wb=[.415-j*.001],
                              consumption=[1.,.001+.00002*j])for j in range(16)]
        gap,sdf,terms=sm.price_data(p,x,c,future)
        F=Fraction.from_float
        q=1/F(c.gross_rate)
        mass=[F(p.beta)*(F(c.consumption[1])/F(y.consumption[1]))**2/16 for y in future]
        self.assertEqual(gap,float(q-sum(mass)))
        np.testing.assert_allclose(sdf,[float(t*16)for t in mass])
        cap=F(x.mature)+sum(F(v)*F(a) for v,a in zip(x.ramp,p.ramp_weights,strict=True))
        rent=F(p.alpha_q)*2/3*(F(c.q)/cap)**3
        left=[F(c.wm)-rent,F(c.wz[0])-F(.45)*rent,F(c.wz[1])-F(.8)*rent,
              F(c.wb[0])+F(.05)*F(c.investment),F(c.wb[1])+F(.05)*F(c.investment)]
        for i,entry in enumerate(terms):
            values=[F([y.wm,y.wz[1],y.wm,y.wz[0],y.wb[0]][i])for y in future]
            expected=sum(v*f for v,f in zip(values,mass,strict=True))*((1-F(.03)) if i<3 else 1)
            self.assertEqual(entry['total'],float(left[i]-expected))
            self.assertEqual(entry['rest'],float(left[i]-q*expected/sum(mass)))
            self.assertAlmostEqual(entry['total'],entry['mass']+entry['rest'])

    def test_support_witnesses(self):
        from scripts.lc_evidence import suffix_stress_support as support
        rng=np.random.default_rng(142)
        nodes=rng.normal(size=(150,13))
        weights,b=support.tests(nodes)
        observed=nodes[:,support.COLS]@weights.T
        self.assertEqual(weights.shape,(2,6))
        np.testing.assert_allclose(np.linalg.norm(weights,axis=1),1.)
        for i in range(2):
            k=int(observed[:,i].argmax())
            self.assertAlmostEqual(observed[k,i],b[i])
            y=nodes[k,support.COLS]+weights[i]*.03
            self.assertAlmostEqual(max(y@weights.T-b),.03)

    def test_pressure_summary(self):
        r=study.validate(read(study.OUT))
        self.assertEqual(r['replay']['exceeded'][sm.I_EULER],140)
        self.assertEqual(sum(x['accepted']for x in r['arms']),200)
        self.assertEqual(r['replay']['role_counts'],dict(before=24,failure=140,zero=48))
        self.assertLess(r['archive']['min_rel'],r['archive']['min_rel_bad'])
        self.assertGreater(r['archive']['lower_pass'],0)
        r['arms'][3]['dates'][1][1]-=3
        with self.assertRaises(ValueError):
            study.validate(r)


if __name__=='__main__':
    unittest.main()

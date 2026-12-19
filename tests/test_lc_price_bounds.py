"""Numerical counterexample searches for the level-ratio restrictions."""
import unittest

import numpy as np

from scripts.lc_evidence import price_bounds as test
from scripts.lc_evidence.record import read


class PriceBounds(unittest.TestCase):
    def test_record(self):
        data = test.validate(read(test.OUT))
        self.assertEqual(len(data['results']),180)
        self.assertTrue(all(v['gap']>0 for v in data['constants']))
        compact = [v for v in data['results'] if v['unit']=='month' and v['scenario']==2 and v['delta']==0]
        self.assertEqual([v['pairs'] for v in compact],[3,1,1])
        self.assertAlmostEqual(compact[0]['floor'],.22206,places=5)

    def test_units(self):
        rng = np.random.default_rng(2066)
        p,q = np.exp(rng.standard_normal((2,41))*[.3])
        p[:4] *= 12
        for c0 in test.PLAN['cases']:
            c = test.constants(c0)
            for err in [0.,.1]:
                table,_ = test.score(p,q,c,err)
                changed,_ = test.score(p*10.,q/10000.,c,err)
                for k in table:
                    self.assertAlmostEqual(table[k],changed[k],places=11)

    def test_slack(self):
        x = np.ones(20)
        q = .97**np.arange(20)
        c = test.constants(test.PLAN['cases'][0])
        self.assertEqual(test.score(x,q,c,0.)[0]['slack'],0)
        self.assertEqual(test.score(x,q*.999**np.arange(20),c,0.)[0]['slack'],19)

    def test_one_step_and_two_step(self):
        # Draw quantities, branch-specific positive state prices and terminal quantities.
        # Construct the smallest price satisfying both E09 and E24. No independence
        # of marginal utility and production is assumed here.
        rng = np.random.default_rng(7231)
        n = 2000
        for case in test.PLAN['cases']:
            U,A,B = (case[k] for k in ('U','A','B'))
            g = test.constants(case)
            stock = rng.uniform(0,case['I'],n)
            q0,q = rng.uniform(0,min(A,U),(2,n))
            y1,y2 = rng.uniform(0,U,(2,n,16))
            y1[(stock>0) & (q<.45),:4] = 0.
            b1 = rng.uniform(0,B,(n,16))
            m = rng.dirichlet(np.ones(16),size=n)*rng.uniform(case['b'],B,(n,1))
            trans = .312+.15*(y1-q[:,None])-.15*b1*(y2-y1)
            p1 = np.where(y1>0,np.maximum(0.,trans),0.)
            p0 = .312+.15*(q-q0)-.15*np.sum(m*(y1-q[:,None]),axis=1)
            kkt = .99*np.sum(m*p1,axis=1)-.02-.05*stock
            self.assertTrue(np.all(np.maximum(p0,kkt)>=g['lower']+g['gain']*(q-q0)-1e-12))

    def test_constant_price_scale(self):
        p = np.array([15.,14.,8.,5.,5.2,1.,2.,1.])
        q = np.array([1.,.9,.85,.80,.71,.6,.65,.7])
        c = test.constants(test.PLAN['cases'][1])
        a,tab = test.score(p,q,c,.01)
        grid = np.linspace(0,c['cap']*np.exp(.01),41)
        self.assertGreater(a['violations'],0)
        for row in tab:
            h,l = row['h'],row['l']
            z = np.exp(.01)
            top = c['upper']+.15*grid*((1+c['B'])*q[h]*z-q[h-1]/z)
            low = c['lower']+c['gain']*grid*(q[l]/z-q[l-1]*z)
            self.assertAlmostEqual(row['limit'],np.max(top/low),places=12)
            necessary = np.maximum(0.,.5*np.log(p[h]*low/(p[l]*top)))
            self.assertAlmostEqual(necessary.min(),row['floor'],places=12)


if __name__=='__main__':
    unittest.main()

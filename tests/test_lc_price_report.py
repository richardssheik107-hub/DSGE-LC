"""No private rows needed to test the accounting and input-coordinate guards."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import price_report as pr

pi,pc = pr.pi,pr.pc


class PriceReport(unittest.TestCase):
    def test_exogenous_history(self):
        tape = np.array([[4,7,15,8],[0,1,12,3]])
        for group,keys in pc.PLAN['cases'].items():
            m = pc.instance(group,keys[0])
            x = np.tile(m.center,(len(tape),1))
            rows = []
            for j,k in enumerate(tape.T):
                if j==0:
                    x[:,:4] += m.eps[k]*m.p.shock_scales
                else:
                    z = m.recover(x,np.tile(m.positive_anchor,(len(tape),1)),np.zeros((len(tape),3)))
                    x = m.successors(x,z)[np.arange(len(x)),k]
                rows.extend(dict(t=j,path=i,state=json.dumps(a.tolist())) for i,a in enumerate(x))
            rows.sort(key=lambda t:(t['path'],t['t']))
            self.assertLess(pr.check_inputs(m,rows,tape),1.e-13)
            saved = json.loads(rows[-1]['state'])
            for i in [0,1,2,3,m.ns-1]:
                u = saved.copy()
                u[i] += .01 if i!=m.ns-1 else np.nan
                rows[-1]['state'] = json.dumps(u)
                with self.assertRaises(ValueError):
                    pr.check_inputs(m,rows,tape)

    def test_stable_divided_differences(self):
        a = np.array([[.03,.13,4.8,.333]])
        b = np.array([[.03,.13-1.e-14,4.3,.26]])
        np.testing.assert_allclose(pr.log_mean_inv(a,b)*(a-b),np.log(a)-np.log(b),atol=1.e-15)
        self.assertEqual(pr.log_mean_inv(a,b)[0,0],1./a[0,0])
        u = np.array([[3.,1.,2.],[5.,4.,2.]])
        parts = pr.contribution(u,u,dict(plus=3*u,minus=-2*u))
        self.assertAlmostEqual(parts['plus'],3.)
        self.assertAlmostEqual(parts['minus'],-2.)
        with self.assertRaises(ValueError):
            pr.contribution(u,u,dict(missing=.99*u))

    def test_distinct_forecast_and_basis(self):
        rng = np.random.default_rng(2026122306)
        p,q,s,j,k = np.exp(rng.normal(0,.01,size=(5,4,69)))
        f,g = p*j,p*k
        obs = dict(spot=p,forward=f,forecast=g,q=q,physical=s)
        t = {n:{name:0.*p for name in cols} for n,cols in pr.COLS.items()}
        t['production']['labor'] = p
        t['basis']['inventory'] = f-p
        t['stock'].update(free=s*.5,own=s*.2,client=s*.3)
        for dates in pc.PLAN['dates'].values():
            e22 = 1.e-8*(g-f)
            b = pr.account(obs,t,e22,dates)
            a = np.stack([p,q,s,p,f,g,p,p,p,p,q,s,g],axis=2)
            exact = pc.table(np.log(a),dates)[0]
            pr.check_month(b,exact,4*(dates[1]-dates[0]))
            v = np.log1p(e22/f)[:,slice(*dates)]
            self.assertAlmostEqual(pr.sd(v),b['risk']['sd_error'],places=14)
            self.assertGreater(b['risk']['sd_premium'],b['risk']['sd_error'])
            self.assertAlmostEqual(b['ps']['free'],exact['cor']['ps']/2)
            self.assertGreater(abs(b['today']['premium']),1.e-5)
            b['today']['premium'] *= -1
            with self.assertRaises(ValueError):
                pr.check_month(b,exact,4*(dates[1]-dates[0]))

    def test_third_isolated(self):
        third = pr.third.separate()
        self.assertEqual(list(third.MODULE),['t'])
        self.assertNotIn('t',pi.MODULE)
        self.assertEqual(third.PLAN['designs']['t'],pc.PLAN['cases']['t'])

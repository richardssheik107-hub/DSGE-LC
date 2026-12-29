import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_dynamics as dyn, dispatch_industry_days as days


def sample():
    random = np.random.default_rng(330)
    c = days.build()
    data = {k:np.exp(random.normal(0,.2,len(c))) for k in
            ('p','q','primary','sc','salt','mica','install','lfp','cpi','ore')}
    return dict(data,month=list(c),days=[r['days'] for r in c.values()]),c


class CalendarConditions(unittest.TestCase):
    def test_units_and_clock(self):
        data,c = sample()
        z,cal = dyn.setup(data,c,55)
        self.assertEqual(len(cal),54)
        t,x,y = dyn.specification((z,cal),'relative','install',2)
        self.assertEqual((len(t),t[0],t[-1],x.shape[1]),(52,3,54,17))
        self.assertEqual(x[0,-2],z['install'][0])
        self.assertEqual(x[0,-1],z['ore'][0])
        self.assertEqual(x[0,-3],z['p'][1])
        self.assertEqual(x[0,-4],z['relative'][1])
        self.assertEqual(x[0,10],cal[0,0])
        d = [(data['sc'][k]/(data['salt'][k]+data['mica'][k])) for k in [2,3]]
        self.assertAlmostEqual(y[0],np.log(d[1]/d[0]))
        self.assertEqual(dyn.specification((z,cal),'p','lfp',1)[1].shape[1],16)

    def test_rank_is_not_silently_dropped(self):
        x = np.ones((12,2))
        reg,fit = dyn.regression(x,np.arange(12.),np.ones(12,bool))
        self.assertIsNone(fit)
        self.assertFalse(reg['ok'])
        reg,fit = dyn.regression(np.eye(5),np.arange(5.),np.ones(5,bool))
        self.assertFalse(reg['ok'])

    def test_slope_and_partial(self):
        data,c = sample()
        t,x,y = dyn.specification(dyn.setup(data,c,55),'p','lfp',1)
        m,f = dyn.regression(x,y,t>0)
        self.assertTrue(m['ok'])
        beta = np.linalg.lstsq(x,y,rcond=None)[0]
        np.testing.assert_allclose(f,x@beta,atol=1.e-11,rtol=0.)
        for i in (0,1):
            other = np.delete(x,-2+i,axis=1)
            def residual(u):
                return u-other@np.linalg.lstsq(other,u,rcond=None)[0]
            r = np.corrcoef(residual(y),residual(x[:,i-2]))[0,1]
            self.assertAlmostEqual(m['partial'][i],r)

    def test_no_training_leak(self):
        data,c = sample()
        a = dyn.setup(data,c,69)
        t,x,y = dyn.specification(a,'q','lfp',1)
        _,p = dyn.transfer(x,y,t,55,68)
        x[t>55,:] *= 2.
        y[t>=55] -= 10.
        _,r = dyn.transfer(x,y,t,55,68)
        self.assertEqual(p['both'][0],r['both'][0])
        self.assertNotEqual(p['observed'][0],r['observed'][0])
        t = np.arange(3,69)
        self.assertEqual(t[~dyn.suppress(t,23,23)].tolist(),[23,24,25,26])

    def test_prefix_does_not_see_suffix(self):
        data,c = sample()
        a,b = dyn.setup(data,c,55)
        data['p'][55:] = np.nan
        data['install'][55:] = -1.
        u,v = dyn.setup(data,c,55)
        np.testing.assert_array_equal(b,v)
        for key in u:
            np.testing.assert_array_equal(a[key],u[key])
        with self.assertRaises(ValueError):
            dyn.setup(data,c,69)

    def test_one_month_can_reverse_a_gain(self):
        p = dict(both=np.array([1.,1.,1.]),base=np.array([10.,.1,.1]))
        p.update(demand=p['base'],ore=p['base'],zero=np.zeros(3))
        _,vs = dyn.evaluate(p,np.zeros(3))
        self.assertGreater(vs['base']['mae_gain'],0.)
        self.assertFalse(vs['base']['improved'])

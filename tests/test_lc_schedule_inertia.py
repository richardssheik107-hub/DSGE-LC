import unittest

import numpy as np

from scripts.lc_evidence import schedule_inertia as s


class ScheduleTests(unittest.TestCase):
    def test_expense(self):
        for kind in s.PLAN['compare']:
            args = s.grid.SCOPE['chosen']
            m = s.Rigid(h=1.,relative=kind,**args)
            prior = s.grid.rv.Reserved(**args)
            x = m.center[None].copy()
            y = m.positive_anchor[None].copy()
            h = np.zeros((1,3))
            x[0,17] += .001
            y[0,16] += .002
            first,second = prior.recover(x,y,h),m.recover(x,y,h)
            dx = .002 if kind=='output' else .001
            amount = m.k*dx*dx/2
            self.assertAlmostEqual(amount,second['extra'][0]-first['extra'][0],places=14)
            self.assertAlmostEqual(amount,(first['next_bonds'][0,1]-second['next_bonds'][0,1])*
                                   first['bond_price'][0],places=14)
            self.assertAlmostEqual(second['next_bonds'][0].sum(),0.,places=13)

    def test_marginal_cost(self):
        for kind in s.PLAN['compare']:
            settings = s.grid.SCOPE['chosen']
            m = s.Rigid(h=4.,relative=kind,**settings)
            old = s.grid.rv.Reserved(**settings)
            x = m.center[None].copy()
            y = m.positive_anchor[None].copy()
            x[0,17] += .001
            y[0,16] += .002
            z = m.recover(x,y,np.zeros((1,3)))
            f = {k:u[:,None,...].copy() for k,u in z.items()}
            f['planned'][0,0] += .004
            f['target_gap'][0,0] = .004
            def raw(t):
                return t.conditions(x,z,f,False,np.ones(1))
            diff = raw(m)-raw(old)
            a = lambda qt,st:2*m.k*((st-(.001 if kind=='plan' else qt))**2+
                           m.p.beta*(.006-st)**2*int(kind=='plan'))
            h = 1e-6
            self.assertAlmostEqual(diff[3],-(a(h,.002)-a(-h,.002))/(2*h),places=10)
            self.assertAlmostEqual(m.k*diff[18],(a(0,.002+h)-a(0,.002-h))/(2*h),places=10)

    def test_tracking(self):
        x = np.arange(28,dtype=float)
        p = .5*x
        v = s.agreement(x,p,-x)
        self.assertAlmostEqual(v['correlation'],1.)
        self.assertAlmostEqual(v['miss'],.5)
        self.assertAlmostEqual(v['predicted'],.5)

    def test_portable(self):
        v = s.validate(s.read(s.OUT))
        self.assertEqual(len(v['runs']),28)
        v['runs'][0]['tracking']['miss'] += .01
        with self.assertRaises(ValueError):
            s.validate(v)

import copy
import unittest

import numpy as np

from scripts.lc_evidence import delivery_timing as t


class DeliveryTiming(unittest.TestCase):
    def test_published(self):
        v = t.validate(t.read(t.OUT))
        self.assertEqual(len(v['records']),76)
        self.assertTrue(all(r['test']['success'] and r['test']['finite_step']>1e-8
                            for r in v['records']))
        failed = [r for r in v['records'] if not r['eligible']]
        self.assertEqual(len(failed),13)
        self.assertTrue(all([k for k,a in r['minimum'].items() if a<=0]==['free'] for r in failed))
        bad = copy.deepcopy(v)
        bad['records'][0]['eligible'] = False
        with self.assertRaises(ValueError):
            t.validate(bad)

    def test_double_entry_and_next_service(self):
        m = t.Timing('independent',.01,.8)
        x = m.center[None].copy()
        x[:,21] = .02
        y = m.positive_anchor[None]
        h = np.zeros((1,3))
        a = m.recover(x,y,h)
        old = t.oj.sr.Starts.recover(m,x,y,h)
        delta = (a['next_bonds']-old['next_bonds'])*a['bond_price'][0]
        E = m.e*a['due_next'][0]/m.loss
        self.assertAlmostEqual(delta[0,2],E*(.27*a['U'][0]-.25*old['U'][0]),places=12)
        self.assertAlmostEqual(delta[0,1]+delta[0,2],m.u*(old['hurry'][0]**2-
                                                          a['hurry'][0]**2)/2,places=12)
        xp = m.successors(x,a)[0]
        np.testing.assert_allclose(xp[:,21],.016+.01*m.signs[:,4])
        z = m.recover(xp,np.repeat(y,32,0),np.repeat(h,32,0))
        f = {k:r[None] for k,r in z.items()}
        r = m.conditions(x,a,f,False)
        gap = a['spot']-.27*a['U']+m.p.storage_linear+m.p.storage_quadratic*a['inv']
        gap -= m.loss*m.p.beta*np.mean(z['spot']+(.75-xp[:,21])*z['U'])
        self.assertAlmostEqual(r[19],float(gap[0]),places=12)
        self.assertAlmostEqual(r[19],m.conditions(x,a,f,True)[19]*m.pref,places=12)

    def test_exact_variance(self):
        a = np.arange(6.,dtype=float).reshape(6,1,1)**2
        paths = []
        for signs in t.product([-1,1],repeat=6):
            path = np.convolve(signs,a[:,0,0])[:6]
            paths.append(np.var(np.diff(path)[1:],ddof=1))
        self.assertAlmostEqual(np.mean(paths),np.sum(t.changes(a,2,6)**2))

    def test_direction_and_corner(self):
        for direction in t.SOURCES:
            m = t.Timing(direction,.04,.8)
            self.assertTrue((abs(m.B[-1])==4).sum()==1)
            self.assertEqual(len(np.unique(m.eps,axis=0)),16)
        with self.assertRaises(ValueError):
            t.Timing('demand',.06,.8)

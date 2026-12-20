import unittest

import numpy as np

from scripts.lc_evidence import early_schedule as ed


class TestEarlySchedule(unittest.TestCase):
    def test_public_run(self):
        v = ed.validate(ed.read(ed.OUT))
        self.assertEqual(len(v['cases']),44)
        self.assertFalse(any('error' in t for t in v['cases']))
        self.assertEqual(sum(t['raw']['failed'] for t in v['cases']),704)
        self.assertLess(max(t['now']['updated'] for t in v['cases']),0)
        self.assertGreater(min(t['support']['minimum'] for t in v['cases']),0)
        self.assertGreater(v['cases'][24]['now']['sources'][3][0],0)
        v['cases'][24]['now']['toll'] += .1
        with self.assertRaises(ValueError):
            ed.validate(v)

    def test_partition(self):
        m = ed.grid.rv.Reserved(**ed.PLAN['anchor'])
        for case in ed.cases():
            known = case['known']
            P = ed.groups(m,known)
            eps = np.zeros_like(m.eps)
            eps[:,known] = m.eps[:,known]
            np.testing.assert_allclose(P@m.eps,eps,atol=1e-14)
            np.testing.assert_array_equal((P>0).sum(1),16//(2**len(known)))

    def test_forecast_and_invoice(self):
        case = list(ed.cases())[24]
        m = ed.grid.rv.Reserved(**dict(ed.PLAN['anchor'],advance=.25))
        s = ed.lead.solve_linear(m)
        g = ed.augment(m,s,case)
        shock = m.eps@g['B'].T
        impact = shock@g['H'][0]
        np.testing.assert_allclose(ed.groups(m,[0])@impact/2,m.eps@g['r'],atol=1e-13)
        x,z = ed.revised(m,s,g,case,shock)
        y = m.positive_anchor*np.exp(shock@g['H'].T)
        old = m.recover(x,y,np.tile(s['holdings'],(16,1)))
        bill = .5*m.k*((z['q']-z['revision'])**2+(z['revision']-x[:,17])**2-
                       (z['q']-x[:,17])**2)
        np.testing.assert_allclose(z['extra']-old['extra'],bill,atol=1e-15)
        np.testing.assert_allclose((z['next_bonds']-old['next_bonds'])*z['bond_price'][:,None],
                                   bill[:,None]*np.array([0,-1,0,1]),atol=1e-15)
        self.assertGreater(abs(bill).max(),1e-12)
        self.assertLess(ed.lead.schur(g),1e-9)

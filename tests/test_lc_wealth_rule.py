import copy
import unittest

import numpy as np

from scripts.lc_evidence import wealth_rule as wr


class Centers(unittest.TestCase):
    def test_centered_budget(self):
        case = wr.rr.guard.choose()
        m = wr.wc.centered(**case)
        old = wr.rr.grid.rv.Reserved(**case)
        self.assertEqual(m.p,old.p)
        self.assertEqual(m.p.anchor_bonds,old.p.anchor_bonds)
        db = m.c0.next_bonds-old.c0.next_bonds
        np.testing.assert_allclose(db,[0.,-wr.wc.SHIFT,wr.wc.SHIFT,0.])
        np.testing.assert_allclose((1-m.p.beta)*db,m.c0.consumption-old.c0.consumption,atol=1e-14)
        self.assertLess(m.stationary_check({'holdings':np.zeros(3)}),1e-10)
        self.assertEqual(wr.rr.guard.engine().op.Reserved,wr.rr.grid.rv.Reserved)

    def test_transition(self):
        x = np.linspace(-.2,.4,1501)
        z = wr.mix(x)
        self.assertTrue(np.all(np.diff(z)>=0))
        self.assertEqual(z.min(),0.)
        self.assertEqual(z.max(),1.)
        a,b = wr.PLAN['interval']
        self.assertAlmostEqual(wr.mix((a+b)/2),.5)
        for y in (a,b):
            self.assertLess(abs(wr.mix(y+1e-9)-wr.mix(y-1e-9)),1e-13)

    def test_histories(self):
        f,s = wr.new_tapes()
        self.assertEqual(f[2].shape,(16,90))
        self.assertEqual(s[2].shape,(24,69))
        np.testing.assert_array_equal(np.repeat(s[2][:,::23],23,axis=1),s[2])
        self.assertEqual(len(np.unique(f[2])),16)
        np.testing.assert_array_equal(f[2],wr.new_tapes()[0][2])

    def test_reference(self):
        from scripts.lc_evidence import wealth_reference as ref
        v = ref.validate(ref.read(ref.OUT))
        full = wr.validate(wr.read(wr.OUT))
        for name in ('fresh','persistent'):
            self.assertEqual(full['paths'][name]['requested'],v['paths'][name]['requested'])
        self.assertEqual(full['policy']['ordinary'],v['weight'])
        stress = wr.rr.fixed_tapes()[-1][2]
        blocks = wr.new_tapes()[-1][2]
        duplicate = np.argwhere(np.all(blocks[:,None]==stress[None,:],axis=-1))
        self.assertEqual(duplicate.tolist(),[[14,11]])

    def test_coverage(self):
        v = wr.validate(wr.read(wr.OUT))
        w = copy.deepcopy(v)
        w['paths']['stress']['passed'] += 1
        with self.assertRaises(ValueError):
            wr.validate(w)
        v['passed'] = not v['passed']
        with self.assertRaises(ValueError):
            wr.validate(v)

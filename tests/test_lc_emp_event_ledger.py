"""The event ledger is an independent check, not a replacement decision rule."""
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import (emp_anchor as anchor, emp_event_ledger as ledger,
                                 emp_supply as local, sc_entry_ledger as old)
from scripts.lc_evidence.record import read


def models():
    return (anchor.ja.Joint(dict(s=4,label='separate')),anchor.Empirical(anchor.spec('mix')))


def states(m):
    x = np.tile(m.center,(len(m.eps),1))
    x[:,:4] += m.eps*m.p.shock_scales
    x[:,25:27] = .003*m.eps[:,:2]
    return x


def submitted(m,x,d):
    # Deliberately off the equilibrium manifold to distinguish accounting
    # identities from E33, resource, inventory and portfolio conditions.
    n = len(x)
    y = np.tile(m.positive_anchor,(n,1))
    y[:,22:24] *= np.exp(np.array([.002,-.004]))
    y[:,19:22] *= [1.001,1.002,.999]
    y[:,4] *= 1.002
    h = np.tile([.1,-.12,.02],(n,1))
    z = local.technology(m,x,y,h,np.array(d,dtype=float))
    z['settlement_error'] = np.zeros(n)
    return z


class EventLedger(unittest.TestCase):
    def test_parent_reduces_to_296(self):
        for m in models():
            x = states(m)
            for delta in (-.005,0.,.005):
                d = np.array([delta,0.,0.,0.])
                z = submitted(m,x,d)
                before = old.detail(m,x,z,(delta,None))
                now = ledger.detail(m,x,z,d)
                self.assertEqual(now.keys(),before.keys())
                for k in before.keys()-{'errors'}:
                    np.testing.assert_allclose(now[k],before[k],rtol=0.,atol=1.e-13)
                for k,v in before['errors'].items():
                    np.testing.assert_allclose(now['errors'][k],v,rtol=0.,atol=1.e-13)

    def test_all_signs_and_accounts(self):
        plan = read(ledger.REG)
        self.assertEqual(plan['states'],['control','mix'])
        self.assertEqual(plan['order'],['slot_sc','slot_mica','arrival_sc','arrival_mica'])
        for m in models():
            x = states(m)
            for slot,ore in plan['events'].values():
                for a,b in product((-1,1),repeat=2):
                    d = np.array([a*slot,b*slot,a*ore,b*ore])
                    z = submitted(m,x,d)
                    old_x,old_z = x.copy(),{k:v.copy() for k,v in z.items()}
                    r = ledger.detail(m,x,z,d)
                    self.assertLess(max(r['error']),1.e-12)
                    self.assertGreater(min(r['floor']),0.)
                    self.assertGreater(max(r['peak']),plan['raw'])
                    np.testing.assert_array_equal(r['unit'],m.feed0)
                    np.testing.assert_allclose(r['end'],x[:,25:27]+z['raw_buy']-r['use'],
                                               rtol=0.,atol=1.e-13)
                    np.testing.assert_allclose(r['pressure'],z['raw_rho'],rtol=0.,atol=1.e-13)
                    np.testing.assert_array_equal(x,old_x)
                    for k in z:
                        np.testing.assert_array_equal(z[k],old_z[k])

    def test_wrong_event_and_owner_are_rejected(self):
        d = np.array([.005,-.005,-.005,.005])
        for m in models():
            x = states(m)
            z = submitted(m,x,d)
            self.assertLess(max(ledger.detail(m,x,z,d)['error']),1.e-12)
            for i,key in enumerate(('capacity_sc','capacity_mica',
                                    'no_extra_shock_sc','no_extra_shock_mica')):
                wrong = d.copy()
                wrong[i] *= -1
                err = ledger.detail(m,x,z,wrong)['errors']
                self.assertGreater(np.min(abs(err[key])),1.e-5)
                if i>=2:
                    self.assertGreater(np.min(abs(err['arrival_foc_'+ledger.ORES[i-2]])),1.e-4)
            for source,idx,key in [('raw_end',1,'reserve_mica'),('raw_start',0,'opening_sc'),
                                    ('raw_rho',1,'arrival_foc_mica'),('raw_loss',0,'no_extra_shock_sc'),
                                    ('next_bonds',2,'E33.budget_D'),('h',1,'position_zero')]:
                bad = dict(z)
                bad[source] = z[source].copy()
                bad[source][0,idx] += 1.e-4
                err = ledger.detail(m,x,bad,d)['errors']
                self.assertGreater(abs(err[key][0]),1.e-6)
                self.assertLess(max(abs(err[key][1:]-ledger.detail(m,x,z,d)['errors'][key][1:])),1.e-13)
            bad = dict(z,inv=-z['inv'])
            self.assertLess(max(ledger.detail(m,x,bad,d)['floor']),0.)

    def test_both_16_child_reduced_equations(self):
        for m in models():
            x = states(m)[:1]
            d = np.array([-.005,.005,0.,0.])
            z = submitted(m,x,d)
            y = m.successors(x,z)
            zero = np.zeros(4)
            children = submitted(m,y[0],zero)
            cur = ledger.detail(m,x,z,d)
            nxt = ledger.detail(m,y[0],children,zero)
            result, = ledger.audit.branches(m,x,z,y,children,cur,nxt)
            self.assertLess(abs(result['raw']['reduced_crosscheck']),1.e-12)
            self.assertLess(abs(result['raw']['six_cells_next']),1.e-12)
            self.assertGreater(result['peak'],1.e-8)
            for key in ledger.ORES:
                self.assertLess(abs(result['raw']['next_no_extra_shock_'+key]),1.e-12)

    def test_no_other_cost_or_mixed_batch(self):
        m = anchor.Empirical(anchor.spec('rock'))
        x = states(m)
        z = submitted(m,x,np.zeros(4))
        with self.assertRaises(ValueError):
            ledger.detail(m,x,z,np.zeros(4))
        c = models()[0]
        for d in (np.zeros(2),np.zeros((16,4)),np.array([0,0,0,-1]),np.full(4,np.nan)):
            with self.assertRaises(ValueError):
                ledger.detail(c,x,z,d)


if __name__=='__main__':
    unittest.main()

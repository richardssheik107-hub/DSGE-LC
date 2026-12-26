"""Known-price fixtures for the #493 predecessor necessary restrictions."""
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_parent_optimum as parent


class ParentOptimum(unittest.TestCase):
    def family(self,mode='free',quote=12.,plan=2.4,holdings=(0.,0.)):
        eps = np.array(list(product((-1.,1.),repeat=4)))
        m = SimpleNamespace(link=0.,eps=eps,positive_anchor=np.ones(24),
                            c0=SimpleNamespace(q=2.,spot=10.),
                            p=SimpleNamespace(beta=.96,gamma=[1.,2.,1.,0.],
                                              shock_scales=[.1,.2,.3,.4]))
        states = np.zeros((16,27))
        states[:,:4] = eps*np.asarray(m.p.shock_scales)
        states[:,11] = -6.
        states[:,14:16] = holdings
        states[:,16] = quote
        states[:,17] = plan
        low = eps[:,0]<0
        levels = np.ones((16,24))
        levels[:,0] = np.where(low,2.,4.)
        levels[:,4] = np.where(low,10.,16.)
        levels[:,8:10] = np.where(low[:,None],1.,2.)
        controls = np.zeros((16,32))
        controls[:,:24] = np.log(levels)

        def allocation(x,u):
            y = np.exp(u[:,:24])
            spot,c = y[:,4],y[:,7:11]
            old_finance = -x[:,11:14].sum(1)
            inherited_finance = -x[:,14:16].sum(1)
            wealth = old_finance+inherited_finance*(spot-x[:,16])
            bond = np.zeros((len(x),4))
            bond[:,3] = wealth-c[:,3]
            bond[:,0] = -bond[:,3]
            return dict(q=y[:,0],spot=spot,consumption=c,bond_price=np.ones(len(x)),
                        next_bonds=bond,collateral=.01*np.ones(len(x)),h=np.zeros((len(x),3)))

        tree = SimpleNamespace(m=m,mode=mode,volume=.25,unit=10.,allocation=allocation)
        return tree,states,controls

    def test_free_discount_uses_each_owners_consumption(self):
        t,x,u = self.family(holdings=(.25,-.5))
        r = parent.necessary(t,x,u)
        # The second half of the equally likely outcomes has twice the
        # producer and downstream consumption. Its weight falls to 1/4 and 1/2.
        self.assertAlmostEqual(r['valuation_I'],(4*10+16)/5)
        self.assertAlmostEqual(r['valuation_D'],(2*10+16)/3)
        self.assertAlmostEqual(r['valuation_F'],13.)
        self.assertAlmostEqual(r['plan_units'],0.)
        np.testing.assert_allclose([r['gap_I'],r['gap_D'],r['gap_F']],[.08,0.,.1],atol=1.e-13)
        self.assertAlmostEqual(r['firm'],.08)
        self.assertAlmostEqual(r['all_owners'],.1)
        self.assertAlmostEqual(r['kkt'],.1)
        self.assertAlmostEqual(r['min_wealth'],5.5)
        self.assertAlmostEqual(r['support_q'],1.)
        self.assertAlmostEqual(r['support_p'],.6)
        self.assertEqual(r['financial_opposite'],0)

    def test_near_signed_position_box(self):
        t,x,u = self.family(mode='near',holdings=(-.25,0.))
        good = parent.necessary(t,x,u)
        self.assertLess(max(good['all_owners'],good['kkt']),1.e-12)
        x[:,14] = .25
        reverse = parent.necessary(t,x,u)
        np.testing.assert_allclose([reverse['gap_I'],reverse['gap_D'],reverse['gap_F']],
                                   [.08,0.,.1],atol=1.e-13)
        self.assertEqual(reverse['financial_opposite'],1)
        self.assertGreater(reverse['kkt'],0.)
        np.testing.assert_allclose(parent.price_gap(np.array([.25,-.25,0.]),
                                                   np.array([-2.,3.,-4.]),.25),[2.,3.,4.])
        x[:,14] = .3
        with self.assertRaisesRegex(ValueError,'Position in box'):
            parent.necessary(t,x,u)

    def test_invalid_parent_and_unsupported_root_state(self):
        t,x,u = self.family(plan=4.1)
        r = parent.necessary(t,x,u)
        self.assertEqual(r['plan_outside'],1)
        self.assertAlmostEqual(r['plan'],.85)
        for field,index in [('nonshared plan',(0,17)),('fake root innovation',(0,0))]:
            with self.subTest(field=field):
                bad = x.copy()
                bad[index] += 1.e-4
                with self.assertRaises(AssertionError):
                    parent.necessary(t,bad,u)
        with self.assertRaises(ValueError):
            parent.necessary(t,x[:8],u[:8])
        bad = u.copy()
        bad[1,0] += .001
        with self.assertRaises(AssertionError):
            parent.necessary(t,x,bad)
        t.m.link = .1
        with self.assertRaisesRegex(ValueError,'planning cross term'):
            parent.necessary(t,x,u)

    def test_unsolved_signs_do_not_call_allocation_or_read_a_witness(self):
        t = SimpleNamespace(ix=1,mode='free')
        indices = [{'ledger':{'synthetic':{'attempt':None}}}]
        with patch.object(parent.a,'load',side_effect=AssertionError('No private reads')):
            self.assertIsNone(parent.signed_roots(t,None,'synthetic',dict(amount=1.),indices))

    def test_positive_control_tolerance(self):
        # All three owners have the same consumption in each state. The
        # known free-contract price is 13 and the expected output is 3.
        t,x,u = self.family(quote=13.,plan=3.)
        u[:,8:10] = 0.
        with patch.object(parent,'control_inputs',return_value=(None,None,x,u)):
            self.assertLessEqual(parent.positive(None,t),1.e-12)
            x[:,17] += 4*parent.EPS
            with self.assertRaisesRegex(ValueError,'On-policy control'):
                parent.positive(None,t)

    @unittest.skipUnless(parent.OUT.is_file(),'#493 public certificate pending')
    def test_published_certificate_when_present(self):
        self.assertEqual(parent.validate()['id'],493)


if __name__=='__main__':
    unittest.main()

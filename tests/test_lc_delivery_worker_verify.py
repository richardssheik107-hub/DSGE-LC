"""#574. Synthetic accounts and check-only trees without any nonlinear solve."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import delivery_worker_verify as verify
from tests.test_lc_delivery_memory_verify import fixture,states,COVER,RATIO,K
from tests.test_lc_live_combined_verify import system


def forbidden(*args,**kwargs):
    raise AssertionError('A solver residual must not be used here')


def anchor(mode='free'):
    t,x,v = system()
    t.equations = t.measure = t.residual = t.inner = forbidden
    t.mode,t.prob = mode,np.full(8,.125)
    t.unit,t.volume = 1.,.2
    return t,x,v


class Dynamic(unittest.TestCase):
    def test_both_faces_and_nonuniform_children(self):
        m = SimpleNamespace(p=SimpleNamespace(gamma=[1.],beta=.5,debt_floors=[-.5]),
                            c0=SimpleNamespace(output=2.))
        later = np.ones((64,1))
        later[0] = .5
        z = dict(consumption=np.ones((4,1)),bond_price=np.array([.75,.5,.25,.75]),
                 next_bonds=np.array([[-.5],[.5],[-.5],[3.5]]))
        eta,raw,scaled,errors = verify.debt(m,z,dict(consumption=later))
        np.testing.assert_array_equal(eta,[.75-.5*17/16,0.,-.25,.25])
        np.testing.assert_array_equal(raw,[0.,0.,-.25,.25])
        np.testing.assert_array_equal(scaled,[0.,0.,-.5,.5])
        self.assertEqual(errors['worker_multiplier'],.25)
        self.assertEqual(errors['worker_dynamic_error'],1.)  # product at the fourth node
        counts = verify._counts(m,np.zeros((4,27)),z,eta,False)
        self.assertEqual((counts['worker_binding'],counts['worker_negative'],
                          counts['worker_positive'],counts['worker_kind']),(2,1,2,'multiplier'))

    def test_true_binding_never_authorizes_overspending(self):
        t,x,v = anchor()
        z = t.allocation(x,v)
        q = z['bond_price'][0]
        x[:,11] -= q*verify.worker.slack(t.m,z)
        z,errors,low,*_ = verify.controls(t,x,v)
        self.assertGreater(low['strict'],0.)
        self.assertLess(max(errors.values()),1.e-12)
        futures = np.repeat(z['consumption'],16,axis=0)
        futures[:,0] *= 1.1
        eta,_,_,errors = verify.debt(t.m,z,dict(consumption=futures))
        self.assertGreater(eta.item(),0.)
        self.assertLess(max(errors.values()),1.e-12)
        x[:,11] -= .001
        z,errors,*_ = verify.controls(t,x,v)
        self.assertGreater(errors['worker_floor'],.0009)
        z['next_bonds'][:,0] = -.5
        self.assertGreater(verify.household(t.m,x,z)['worker_budget'],.0009)
        x[:,11] = -.52
        self.assertGreater(verify.household(t.m,x,z)['worker_inherited'],.01)

    def test_only_worker_removed_from_strict(self):
        margins = dict(urgency=np.array([-2.]),inv=np.zeros(1),debt_D=np.zeros(1),
                       debt_W=np.array([-.2]),debt_I=np.ones(1),net_fee=np.ones(1),
                       collateral=np.ones(1),consumption_F=np.ones(1))
        for key in ('debt_I','net_fee','collateral','consumption_F'):
            bad = dict(margins,**{key:np.array([-.01])})
            self.assertEqual(verify.worker.strict(bad,bad['debt_W'],-.2),-.01)
        with self.assertRaises(ValueError):
            verify.worker.strict(margins,margins['debt_W'],0.)

    def test_full_conditional_ledger_both_modes(self):
        for mode in ('free','near'):
            t,x,v = anchor(mode)
            z = t.allocation(x,v)
            child = t.m.successors(x,z)[:,1::2].reshape(8,27)
            choices = np.repeat(v,8,axis=0)
            errors,_,eta = verify.parent(t,x,z,child,choices,True)
            self.assertLess(abs(eta.item()),1.e-12)
            for key in ('worker_e35_raw','worker_e35_scaled','twins_raw','twins_scaled',
                        'fold_raw','fold_scaled','leaf_match','valuation','stock_link'):
                self.assertLess(errors[key],1.e-12,key)
            self.assertIn('free_futures' if mode=='free' else 'interval',errors)
            for owner in (1,3):
                fault = choices.copy()
                fault[0,7+owner] += .01
                bad,_,_ = verify.parent(t,x,z,child,fault,True)
                self.assertGreater(bad['bond_foc'],1.e-5)
            choices[0,7] -= .01
            bad,_,mu = verify.parent(t,x,z,child,choices,True)
            self.assertLess(mu.item(),-1.e-5)
            self.assertGreater(bad['worker_multiplier'],1.e-5)
            self.assertGreater(bad['worker_labor'],1.e-5)
            child[0,17] += .01
            self.assertGreater(verify.parent(t,x,z,child,choices,False)[0]['transition'],.009)


class Boundary(unittest.TestCase):
    def test_absorption_and_wrong_sign(self):
        t,x,v = anchor()
        z = t.allocation(x,v)
        cost = (z['bond_price']*verify.worker.slack(t.m,z)).item()
        x[:,11] -= cost
        t.policy[10,11] = .05*t.m.scale[11]/cost
        z = t.allocation(x,v)
        errors,gap = verify.leaf(t,x,v,z)
        self.assertLess(max(errors.values()),1.e-12)
        self.assertAlmostEqual(gap.item(),.05)
        counts = verify._counts(t.m,x,z,gap,True)
        self.assertEqual((counts['worker_binding'],counts['worker_kind']),(1,'absorption'))
        t.policy[10,11] *= -1
        errors,_ = verify.leaf(t,x,v,z)
        self.assertGreater(errors['worker_leaf_error'],.049)
        self.assertGreater(errors['worker_absorption_sign'],.049)

    def test_reallocation_needs_labor_and_terminal_clearing(self):
        t,x,v = anchor()
        original = t.allocation(x,v)
        amount = .01*original['consumption'][0,0]
        v[:,7] = np.log(.99)
        v[:,10] = np.log1p(amount/original['consumption'][0,3])
        z = t.allocation(x,v)
        errors = verify.household(t.m,x,z)
        self.assertLess(errors['worker_budget'],1.e-12)
        self.assertGreater(errors['worker_labor'],1.e-6)
        self.assertGreater(verify.leaf(t,x,v,z)[0]['leaf_raw'],1.e-6)

    def test_downstream_binding_retained(self):
        t,x,v = anchor()
        limit = .84*t.m.positive_anchor[9]
        x[:,13] += limit-verify.credit.capacity(t.m,x,t.allocation(x,v))
        v[:,9] = np.log(.84)
        errors,_ = verify.leaf(t,x,v,t.allocation(x,v))
        self.assertLess(errors['leaf_complement'],1.e-12)
        self.assertGreater(errors['leaf_resources'],1.e-5)
        v[:,9] += .001
        errors,_ = verify.leaf(t,x,v,t.allocation(x,v))
        self.assertGreater(errors['leaf_complement'],1.e-6)

    def test_signed_history_without_mutation(self):
        t,v = fixture()
        t.equations = t.measure = t.residual = forbidden
        original = t.s
        delta = verify.memory.bounds(t)
        root = verify.memory.root(t,COVER,K,RATIO,delta)
        x = states(t,v,root)
        result = list(verify._replay(t,x,v,COVER,K,RATIO,delta))
        self.assertEqual([r[2] for r in result],[K,K-1])
        self.assertIs(t.s,original)
        self.assertTrue(all(r[0] is not t and len(r[1])==5 for r in result))
        with self.assertRaises(ValueError):
            verify.verify(t,x,v,COVER,K,RATIO,delta*1.1)
        bad = [*v[:-1],v[-1][:-1]]
        with self.assertRaises(ValueError):
            verify.verify(t,x,bad,COVER,K,RATIO,delta)
        self.assertIs(t.s,original)


if __name__=='__main__':
    unittest.main()

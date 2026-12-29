"""Synthetic #803 terminal and local derivative checks."""
from types import MethodType
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import (dispatch_leaf, dispatch_model, dispatch_pool_local as audit,
                                 dispatch_pool_accounts as accounts, dispatch_pool_model as model,
                                 live_cap, live_credit, live_quota, live_tree)
from tests.test_lc_dispatch_leaf import tree


def setup(n=1):
    """Original primitive D economics, with in-memory worker tree methods."""
    core,x,v = tree(n)
    m = core.m
    core.ix,core.mode,core.adjust,core.id = 1,'near',1.,607
    core.prob = np.full(8,.125)
    core.volume,core.unit = m.c0.q,m.c0.spot/m.c0.q
    core.move = MethodType(live_tree.Tree.move,core)
    core.original_residual = MethodType(live_tree.Tree.residual,core)

    def unconstrained(s,z,child,scaled):
        eq = live_cap.Cap.equations(core,s,z,child,scaled)
        g = eq[:,19] if scaled else eq[:,19]/m.pref
        stock = z['inv']/m.qref
        eq[:,19] = np.where(stock.real<g.real,stock if scaled else z['inv'],eq[:,19])
        val = live_quota.values(m,z,child)
        market = live_quota.projected(z['h'],z['forward'],val,core.volume,core.unit)
        eq[:,10:13] = market/np.array([m.c0.spot,m.c0.q,m.c0.q]) if scaled else market
        return eq

    core.unconstrained = unconstrained
    core.equations = MethodType(live_credit.equations,core)
    return core,x,v


class DispatchPoolLocalTest(TestCase):
    def test_zero_weight_retains_all_legacy_leaf_rows(self):
        core,x,v = setup(2)
        v[:,0] = [-.013,.019]
        with dispatch_model.installed(core,'both'), model.installed(core,0.) as t:
            z = t.allocation(x,v)
            original = core.allocation(x,v)
            for k in original:
                assert_array_equal(original[k],z[k])
            errors = audit.leaf(t,x,v,z)
            old_errors = dispatch_leaf.leaf(core,x,v,original)
            for k,e in old_errors.items():
                self.assertAlmostEqual(errors[k],e,places=11)
            for scale in (True,False):
                assert_array_equal(t.residual(x,v,None,scale),core.residual(x,v,None,scale))

    def test_off_anchor_pool_and_credit_leaf(self):
        core,x,v = setup(2)
        v[:,0] = [-.019,.028]
        x[:,5] *= [.94,1.03]
        for alpha in (.37,1.):
            with dispatch_model.installed(core,'both'), model.installed(core,alpha) as t:
                z = t.allocation(x,v)
                m,p = t.m,t.m.p
                cap = accounts.capacity(m,x,z)
                states,choices = x.copy(),v.copy()
                value = .87*m.positive_anchor[9]
                states[:,13] += value-cap
                choices[:,9] = np.log(.87)
                errors = audit.leaf(t,states,choices)
                for name in ('leaf_match','leaf_pool_inputs','leaf_pool_marginals',
                             'leaf_buyer_technology','leaf_pool_budget','leaf_row','leaf_cap'):
                    self.assertLess(errors[name],1.e-11,name)
                if alpha==1.:
                    assert_allclose(z['pool_marginal_f'],z['pool_marginal_l'],atol=1.e-13,rtol=0.)
                self.assertGreater(errors['leaf_quantity'],1.e-5)

    def test_faults_are_visible_to_leaf_readback(self):
        core,x,v = setup()
        with dispatch_model.installed(core,'both'), model.installed(core,.4) as t:
            z = t.allocation(x,v)
            bad = dict(z,pool_marginal_l=z['pool_marginal_l']+.01)
            self.assertGreater(audit.leaf(t,x,v,bad)['leaf_pool_marginals'],.0099)
            exact = t.residual
            def wrong(s,u,child=None,scaled=True):
                rows = exact(s,u,child,scaled)
                if scaled:
                    rows[:,9] += .001
                return rows
            with patch.object(t,'residual',side_effect=wrong):
                self.assertAlmostEqual(audit.leaf(t,x,v,z)['leaf_match'],.001)

    def test_complex_step_matches_full_parent_and_child_stencils(self):
        core,x,v = setup()
        v[:,0] = .021
        v[:,19:22] = [.005,-.007,.008]
        child = np.broadcast_to(v,(8,32)).copy()
        child[:,4] += np.linspace(.009,.022,8)
        child[:,0] += np.linspace(.009,.027,8)
        with dispatch_model.installed(core,'both'), model.installed(core,.61) as t:
            terminal = audit.derivatives(t,x,v)
            parent = audit.derivatives(t,x,v,child)
            self.assertEqual((terminal['columns'],parent['columns']),(59,315))
            self.assertGreater(parent['outputs'],terminal['outputs']+8*27)
            self.assertLess(max(parent['stencil'],parent['half']),1.e-8)

    def test_certificate_rejects_kink_and_discarded_imaginary_part(self):
        with self.assertRaisesRegex(ValueError,'kink'):
            audit.jacobian(lambda x:(x,x.real>.2),np.array([.2]))
        with self.assertRaisesRegex(ValueError,'derivative check'):
            audit.jacobian(lambda x:(x.real**2,x.real>0.),np.array([.2]))


if __name__=='__main__':
    main()


"""Clock ledger, utility kernel and terminal checks without solving a tree."""
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_clock_audit as audit, dispatch_clock_model as model, dispatch_model
from tests.test_lc_dispatch_pool_local import setup


def dated(x,v,holding,layer):
    return (np.column_stack((x,np.broadcast_to(holding,len(x)),np.full(len(x),layer))),
            np.column_stack((v,np.zeros(len(x)))))


class ClockAudit(TestCase):
    def test_cash_distinguishes_purchase_use_and_the_two_fees(self):
        core,x,v = setup(2)
        v[:,0] += [.015,.025]
        with dispatch_model.installed(core,'both'):
            t = model.Clock(core,.31)
            x,v = dated(x,v,[.04,.13],2)
            v[:,32] = [.05,-.09]
            z = t.allocation(x,v)
            report = audit.detail(t,x,v,z)
            assert_allclose(z['buyer_stock'],.31*z['ds'],atol=1.e-13)
            assert_allclose(z['buyer_use'],.69*z['ds']+.99*x[:,27],atol=1.e-13)
            for name in ('E33.budget_D','E33.budget_W','E33.budget_I','bond_ledger','tech','flex',
                         'clock_cash_W','clock_cash_D','clock_buyer_fee','buyer_balance','joint_material'):
                self.assertLess(max(abs(report['errors'][name])),2.e-12,name)
            cor = dict(z,buyer_value=z['flex_price'])
            error = audit.detail(t,x,v,cor)['errors']['clock_buyer_value']
            self.assertGreater(max(abs(error)),1.e-3)
            cash = dict(z,next_bonds=z['next_bonds'].copy())
            cash['next_bonds'][:,2] -= z['buyer_fee']/z['bond_price']
            assert_allclose(audit.detail(t,x,v,cash)['errors']['E33.budget_D'],-z['buyer_fee'],atol=2.e-12)

    def test_buyer_uses_child_input_value_and_both_collateral_signs(self):
        core,x,v = setup()
        with dispatch_model.installed(core,'both'):
            t = model.Clock(core,.23)
            x,v = dated(x,v,.02,3)
            v[:,32] = -.07
            z = t.allocation(x,v)
            states = t.move(x,z).reshape(-1,29)
            u = np.repeat(v,8,axis=0)
            u[:,32] = np.linspace(-.035,.073,8)
            u[:,9] += np.linspace(.009,-.009,8)
            child = t.allocation(states,u,leaf=True)
            full = {k:np.repeat(w,2,axis=0) for k,w in child.items()}
            target = t.raw_gap(z,full)
            assert_allclose(audit.buyer(t,x,v,full),target,atol=1.e-13)
            full['buyer_value'] += .02
            self.assertGreater(abs(t.raw_gap(z,full)-target)[0],1.e-3)
            assert_allclose(audit.buyer(t,x,v,full),target,atol=1.e-13)
            full['consumption'][::2,2] *= 1.07
            self.assertGreater(abs(audit.buyer(t,x,v,full)-target)[0],1.e-3)
            self.assertTrue(np.all(states[:,28]==4.))
            self.assertTrue(np.all(child['buyer_stock']==0.))

    def test_leaf_uses_inherited_material_once_and_reprojects_debt(self):
        core,x,v = setup(2)
        v[:,0] += [-.019,.017]
        with dispatch_model.installed(core,'both'):
            t = model.Clock(core,.46)
            x,v = dated(x,v,[.05,.09],4)
            b = audit.detail(t,x,v,leaf=True)
            value = .88*t.m.positive_anchor[9]
            x[:,13] += value-b['limit']
            v[:,9] = np.log(.88)
            z = t.allocation(x,v,leaf=True)
            assert_allclose(z['buyer_use'],z['ds']+.99*x[:,27],atol=1.e-13)
            errors = audit.leaf(t,x,v,z)
            for k in ('leaf_match','leaf_cap','leaf_row','leaf_clock'):
                self.assertLess(errors[k],2.e-12,k)
            v[:,32] += .02
            errors = audit.leaf(t,x,v)
            self.assertGreater(errors['leaf_clock'],.019)
            self.assertLess(errors['leaf_match'],2.e-12)
            actual = t.residual

            def bad(s,a,child=None,scaled=True):
                r = actual(s,a,child,scaled)
                if scaled:
                    r[:,32] = -r[:,32]
                return r

            with patch.object(t,'residual',side_effect=bad):
                self.assertGreater(audit.leaf(t,x,v)['leaf_match'],1.e-4)

    def test_original_endpoint_and_wrong_clock_stage(self):
        core,x,v = setup(2)
        with dispatch_model.installed(core,'both'):
            t = model.Clock(core,0.)
            X,V = dated(x,v,0.,4)
            current = t.allocation(X,V,leaf=True)
            for k,z in core.allocation(x,v).items():
                assert_allclose(current[k],z,atol=2.e-13)
            self.assertLess(audit.leaf(t,X,V)['leaf_match'],2.e-12)
            X[:,28] -= 1.
            with self.assertRaisesRegex(ValueError,'terminal allocation'):
                audit.detail(t,X,V,current,leaf=True)


if __name__=='__main__':
    main()

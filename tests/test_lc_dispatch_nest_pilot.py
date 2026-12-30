"""Synthetic endpoint economics and dual-sign audit checks."""
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import (dispatch_nest_audit as audit,
                                 dispatch_nest_model as formula,
                                 dispatch_model)
from tests.test_lc_dispatch_pool_accounts import children
from tests.test_lc_dispatch_pool_local import setup


class ProcessingAudit(TestCase):
    def test_static_endpoints_and_zero_bytes(self):
        core,x,v = setup(3)
        v[:,0] += [.016,-.023,.024]
        v[:,3] += [.006,-.004,.012]
        v[:,7] += .01
        with dispatch_model.installed(core,'both'):
            zero,one = [formula.Nested(core,h,audit.SHARE) for h in (0.,1.)]
            legacy = core.allocation(x,v)
            first = zero.allocation(x,v)
            second = one.allocation(x,v)
            for k in legacy:
                assert_array_equal(first[k],legacy[k])
            for t,z in ((zero,first),(one,second)):
                self.assertGreater(np.max(abs(z['raw_bond_sum'])),1.e-4)
                self.assertLess(max(audit.static(t,x,v,z).values()),1.e-11)
            self.assertGreater(np.max(abs(first['yb']-second['yb'])),1.e-6)
            assert_allclose(second['pool_marginal_l'],second['flex_price'],rtol=1.e-14)
            tampered = dict(first,pb=first['pb'].copy())
            tampered['pb'][0] = np.nextafter(tampered['pb'][0],np.inf)
            self.assertGreater(audit.static(zero,x,v,tampered)['zero_allocation'],0.)

    def test_primal_cash_and_marginal_tampering(self):
        core,x,v = setup(2)
        v[:,0] += [.01,.024]
        with dispatch_model.installed(core,'both'):
            t = formula.Nested(core,1.,audit.SHARE)
            z = t.allocation(x,v)
            for k in ('ds','picked','yb','pb','nd','nw','output','pool_use','queue_shadow',
                      'pool_marginal_f','pool_marginal_l','dispatch_bill'):
                wrong = dict(z,**{k:z[k]+.003})
                self.assertGreater(audit.static(t,x,v,wrong)['formula_'+k],.0029,k)
            for k,row in [('nprocess','processing'),('nassembly','assembly'),('material','relative_mass')]:
                wrong = dict(z,**{k:z[k]+.002})
                self.assertGreater(audit.static(t,x,v,wrong)[row],.0019,k)
            for j,owner in enumerate('WIDF'):
                wrong = dict(z,next_bonds=z['next_bonds'].copy())
                wrong['next_bonds'][0,j] += .004
                self.assertGreater(audit.static(t,x,v,wrong)['E33.budget_'+owner],.001)

    def test_order_equations_check_both_collateral_twins(self):
        core,x,v = setup(2)
        v[:,0] += [.01,.024]
        with dispatch_model.installed(core,'both'):
            for h in (0.,1.):
                t = formula.Nested(core,h,audit.SHARE)
                z = t.allocation(x,v)
                compact = children(t,x,v,z)
                full = {k:np.repeat(a,2,axis=0) for k,a in compact.items()}
                order,queue,hold = audit._orders(t,x,z,full)
                first,second = t.order_rows(x,z,full,False)
                assert_allclose([order,queue],[first,second],atol=1.e-13)
                assert_allclose(audit._orders(t,x,z,compact),[order,queue,hold],atol=1.e-13)
                full['pool_marginal_l'][:] += .02
                assert_allclose(audit._orders(t,x,z,full),[order,queue,hold],atol=1.e-13)
                full['consumption'][::2,2] *= 1.2
                changed = audit._orders(t,x,z,full)
                self.assertGreater(max(abs(changed[1]-queue)),.001)
                assert_allclose(changed[2],hold,atol=1.e-13)

    def test_leaf_matches_both_endpoints_and_flags_wrong_scale(self):
        core,x,v = setup(2)
        v[:,0] += [.016,-.023]
        with dispatch_model.installed(core,'both'):
            for h in (0.,1.):
                t = formula.Nested(core,h,audit.SHARE)
                result = audit.leaf(t,x,v)
                self.assertLess(result['leaf_match'],1.e-12)
                self.assertGreater(result['leaf_quantity'],1.e-5)
                if h == 0.:
                    self.assertEqual(result['zero_leaf'],0.)
                true = t.residual

                def wrong(x,v,child=None,scaled=True):
                    rows = true(x,v,child,scaled)
                    if scaled:
                        rows[:,2] += .002
                    return rows

                with patch.object(t,'residual',side_effect=wrong):
                    self.assertAlmostEqual(audit.leaf(t,x,v)['leaf_match'],.002)

    def test_layout_refuses_intermediate_path_and_missing_layers(self):
        core,x,v = setup(1)
        with dispatch_model.installed(core,'both'):
            middle = formula.Nested(core,.5,audit.SHARE)
            with self.assertRaisesRegex(ValueError,'Only the registered'):
                audit.static(middle,x,v)
            one = formula.Nested(core,1.,audit.SHARE)
            with self.assertRaisesRegex(ValueError,'native'):
                audit.verify(one,[x],[v],dict(sign=1))


    def test_full_parent_rows_and_retained_eight_reconcile(self):
        core,x,v = setup(1)
        with dispatch_model.installed(core,'both'):
            for h in (0.,1.):
                t = formula.Nested(core,h,audit.SHARE)
                z,_,_,_,_,clear = audit._controls(t,x,v)
                states = t.move(x,z).reshape(-1,27)
                choices = np.repeat(v,8,axis=0)
                errors,_ = audit.parent(t,x,v,z,clear,states,choices,True)
                for k in ('fold_raw','fold_scaled','pair','transition','leaf_match','order_twins'):
                    self.assertLess(errors[k],1.e-12,k)
                true = t.equations

                def wrong(x,z,future,scaled=True):
                    rows = true(x,z,future,scaled)
                    rows[:,5] += .002
                    return rows

                with patch.object(t,'equations',side_effect=wrong):
                    errors,_ = audit.parent(t,x,v,z,clear,states,choices,True)
                    self.assertAlmostEqual(errors['fold_raw'],.002)

    def test_verify_rebuilds_all_layers_for_each_root_sign(self):
        core,x,v = setup(1)
        with dispatch_model.installed(core,'both'):
            t = formula.Nested(core,1.,audit.SHARE)
            root = t.s
            shock = 2.*t.m.p.shock_scales[3]
            rho = t.m.p.shock_persistence[3]
            given = [np.repeat(root[None],8**j,axis=0) for j in range(5)]
            controls = [np.repeat(v,8**j,axis=0) for j in range(5)]
            schedule = []

            def opening(t,key,sign):
                opened = np.r_[root.copy(),0.]
                if sign == 0:
                    opened[3] -= shock
                return opened

            def states(t,controls):
                delta = t.s[3]-root[3]
                layers = [a.copy() for a in given]
                for j,layer in enumerate(layers):
                    layer[:,3] += delta*rho**j
                schedule.append(float(delta))
                return layers

            def sign_audit(t,layers,choice,key,side):
                self.assertEqual([len(a) for a in layers],[1,8,64,512,4096])
                self.assertIs(choice,controls)
                self.assertAlmostEqual(layers[-1][0,3]-root[3],schedule[-1]*rho**4)
                return dict(sign=side)

            with (patch.object(audit.base,'_opening',side_effect=opening),
                  patch.object(audit.old.arrival.b,'states',side_effect=states),
                  patch.object(audit,'_sign',side_effect=sign_audit)):
                rows = audit.verify(t,given,controls,dict(sign=1))
                self.assertEqual([a['sign'] for a in rows],[1,0])
                self.assertIs(t.s,root)
                given[-1] = given[-1][:-1]
                with self.assertRaisesRegex(ValueError,'Complete signed layers'):
                    audit.verify(t,given,controls,dict(sign=1))
            self.assertEqual(len(schedule),2)
            assert_allclose(schedule,[0.,-shock])


if __name__ == '__main__':
    main()

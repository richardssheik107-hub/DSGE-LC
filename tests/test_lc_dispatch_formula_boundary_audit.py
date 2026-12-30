"""Synthetic terminal worker complement and the original formula fold."""
from unittest import TestCase, main

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import (dispatch_formula_boundary as model,
                                 dispatch_formula_boundary_audit as audit,
                                 dispatch_model)
from tests.test_lc_dispatch_pool_local import setup


class WrongTerminalRow(model.Boundary):
    def residual(self,x,v,child=None,scaled=True):
        value = super().residual(x,v,child,scaled)
        if child is None:
            value[:,11] += .002
        return value


class FormulaBoundaryAudit(TestCase):
    def set_worker(self,t,x,v,room,gap):
        x,v = x.copy(),v.copy()
        target = audit.prior.production.target(t.core,x,t.allocation(x,v)['spot'])
        v[:,10] = target[:,10]+gap
        before = t.allocation(x,v)
        x[:,11] += before['bond_price']*(room-audit.worker.slack(t.m,before))
        return x,v

    def test_only_terminal_workers_may_reach_the_floor(self):
        core,x,v = setup(2)
        with dispatch_model.installed(core,'both'):
            t = model.Boundary(core,1.,audit.prior.SHARE)
            x,v = self.set_worker(t,x,v,0.,.05)
            z,_,strict,*_ = audit.prior._controls(t,x,v)
            self.assertLess(abs(strict['strict']),1.e-13)
            self.assertGreater(audit.worker.update_strict(t.core,x,z,strict)['strict'],0.)
            audit_result = audit.leaf(t,x,v,z)
            for k in ('worker_leaf_error','worker_cash','worker_control','worker_row','leaf_match'):
                self.assertLess(audit_result[k],1.e-12,k)
            self.assertEqual(audit_result['other_terminal_rows'],0.)
            self.assertEqual(audit._worker_census(audit.worker.slack(t.m,z))['worker_binding'],2)
            for scaled in (False,True):
                assert_allclose(t.residual(x,v,None,scaled)[:,10],0.,atol=1.e-13)
            legacy = audit.formula.Formula(core,1.,audit.prior.SHARE)
            assert_allclose(legacy.residual(x,v,None,True)[:,10],.05,atol=1.e-13)

    def test_worker_below_floor_or_negative_financial_adjustment_fails(self):
        core,x,v = setup(2)
        with dispatch_model.installed(core,'both'):
            t = model.Boundary(core,1.,audit.prior.SHARE)
            for room,gap in ((-.014,.06),(.03,-.02)):
                a,b = self.set_worker(t,x,v,room,gap)
                e = audit.leaf(t,a,b)
                self.assertGreater(e['worker_leaf_error'],.01)
                self.assertGreater(e['worker_absorption'],1.e-5)
                self.assertLess(e['worker_row'],1.e-13)
            self.assertEqual(audit._worker_census(np.array([-.014,0.,.03]))['worker_over'],1)

    def test_terminal_strict_screen_preserves_nonworker_limits(self):
        margins = {k:np.array([v]) for k,v in dict(
            debt_W=0.,debt_I=-.02,debt_D=0.,urgency=0.,inv=0.,net_fee=.2,collateral=.4).items()}
        self.assertEqual(audit.worker.strict(margins,np.array([0.]),-.02),-.02)
        margins['debt_I'][:] = .03
        self.assertEqual(audit.worker.strict(margins,np.array([0.]),0.),.03)

    def test_untouched_rows_checked_bytewise(self):
        core,x,v = setup(1)
        with dispatch_model.installed(core,'both'):
            faulty = WrongTerminalRow(core,1.,audit.prior.SHARE)
            e = audit.leaf(faulty,x,v)
            self.assertGreaterEqual(e['other_terminal_rows'],1.)
            self.assertLess(e['worker_row'],1.e-13)

    def test_full_parent_and_two_collateral_signs_at_both_endpoints(self):
        core,x,v = setup(1)
        with dispatch_model.installed(core,'both'):
            for h in (0.,1.):
                t = model.Boundary(core,h,audit.prior.SHARE)
                old = audit.formula.Formula(core,h,audit.prior.SHARE)
                z,_,_,_,_,clear = audit.prior._controls(t,x,v)
                states = t.move(x,z).reshape(-1,27)
                controls = np.repeat(v,8,axis=0)
                e,l = audit._parent(t,old,x,v,z,clear,states,controls,True)
                for k in ('unchanged_dynamic','fold_raw','fold_scaled','worker_row','leaf_match','pair'):
                    self.assertLess(e[k],1.e-12,k)
                self.assertTrue(np.isfinite(l['strict']))
                if h == 0.:
                    self.assertEqual(e['zero_leaf'],0.)

    def test_incomplete_layers_rejected(self):
        core,x,v = setup(1)
        with dispatch_model.installed(core,'both'):
            t = model.Boundary(core,1.,audit.prior.SHARE)
            with self.assertRaisesRegex(ValueError,'Original full-weight'):
                audit.verify(t,[x],[v],dict(sign=1))


if __name__ == '__main__':
    main()

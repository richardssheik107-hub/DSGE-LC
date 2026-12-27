"""Synthetic parity and accounting checks for the seller's terminal stock floor."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import (delivery_leaf_check, dispatch_guard_leaf as guard,
                                 dispatch_leaf, dispatch_model, live_tree)
from tests.test_lc_delivery_leaf_fast import complex_frame
from tests.test_lc_dispatch_leaf import tree


def dated_floor(m, x, v):
    order = m.positive_anchor[2]*np.exp(v[:,2])
    delivery = (1.-m.late)*order+m.late*x[:,5]
    return m.guard_rho*(1.-m.tau)*(1.-m.e)*delivery/m.loss


@contextmanager
def canonical(t, rho):
    old = t.residual
    t.m.guard_rho = rho

    def residual(x, v, scaled=True):
        result = old(x,v,scaled=scaled)
        m = t.m
        book = t.allocation(x,v)
        cash = x.copy()
        cash[:,12:14] += (x[:,14:16]-t.h[:2])*(book['spot']-x[:,16])[:,None]
        gap = v[:,17]-t.start(cash)[:,17]
        inventory = m.positive_anchor[17]*np.exp(v[:,17])-m.qref
        quantity = (inventory-dated_floor(m,x,v))/m.qref
        result[:,17] = np.where(quantity.real < gap.real,quantity,gap)
        return result

    try:
        t.residual = residual
        yield
    finally:
        t.residual = old
        del t.m.guard_rho


def face_fixture(t, x, v):
    m = t.m
    x[:,5] *= np.linspace(.96,1.05,len(x))
    v[:,2] = np.linspace(-.025,.013,len(x))
    B = dated_floor(m,x,v)
    slack = np.linspace(.004,.014,len(x))
    v[:,17] = np.log((m.qref+B+slack)/m.positive_anchor[17])
    t.policy[17,0] = 1.
    difference = np.where(np.arange(len(x)) % 2, -.015, .015)
    target = v[:,17]-slack/m.qref-difference
    x[:,0] = t.center[0]+m.scale[0]*target


class DispatchGuardLeafTest(unittest.TestCase):
    def test_zero_share_recovers_existing_leaf_checks(self):
        t, x, v = tree(2)
        v[:,0] = [-.006,.008]
        with dispatch_model.installed(t,'both'):
            z = t.allocation(x,v)
            baseline = dispatch_leaf.leaf(t,x,v,z)
            with canonical(t,0.):
                actual = guard.leaf(t,x,v,z)
            self.assertEqual(set(baseline),set(actual))
            assert_allclose(list(actual.values()),list(baseline.values()),atol=1.e-14,rtol=0.)

    def test_binding_floor_replaces_all_affected_aggregates_and_leaves_others(self):
        t, x, v = tree()
        with dispatch_model.installed(t,'both'):
            with canonical(t,.5):
                m = t.m
                B = dated_floor(m,x,v)
                v[:,17] = np.log((m.qref+B)/m.positive_anchor[17])
                t.policy[17,0] = 1.
                x[:,0] = t.center[0]+m.scale[0]*(v[:,17]-.1)
                z = t.allocation(x,v)
                raw = guard.leaf(t,x,v,z)
                self.assertGreater(B[0],0.)
                for key in ('leaf_inventory','leaf_target','leaf_match'):
                    self.assertLess(raw[key],1.e-11,key)

                # Ignoring the guard row would still produce a finite old leaf.
                normative = t.residual
                def unguarded(a,u,scaled=True):
                    got = normative(a,u,scaled=scaled)
                    got[:,17] = np.minimum(
                        u[:,17]-t.start(a)[:,17],
                        (m.positive_anchor[17]*np.exp(u[:,17])-m.qref)/m.qref)
                    return got
                t.residual = unguarded
                wrong = guard.leaf(t,x,v,z)
                self.assertGreater(wrong['leaf_match'],.001)
                for key in set(raw)-set(guard.GUARD_CHECKS):
                    self.assertEqual(raw[key],wrong[key])
                t.residual = normative

                v[:,17] -= .002
                failed = guard.leaf(t,x,v,t.allocation(x,v))
                self.assertGreater(failed['leaf_inventory'],1.e-4)
                self.assertGreater(failed['leaf_target'],1.e-4)
                self.assertLess(failed['leaf_match'],1.e-11)

    def test_fast_real_and_complex_rows_match_on_both_faces(self):
        for rho in (0.,.25,.5):
            with self.subTest(rho=rho):
                t, x, v = tree(6)
                with dispatch_model.installed(t,'both'), canonical(t,rho):
                    face_fixture(t,x,v)
                    I = t.m.positive_anchor[17]*np.exp(v[:,17])-t.m.qref
                    room = (I-dated_floor(t.m,x,v))/t.m.qref
                    canonical_gap = v[:,17]-t.start(x)[:,17]
                    self.assertTrue((room[::2] < canonical_gap[::2]).all())
                    self.assertTrue((room[1::2] > canonical_gap[1::2]).all())
                    for args in ((x,v),complex_frame(x,v)):
                        before = [z.copy() for z in args]
                        delivery_leaf_check.same((guard.fast_leaf(t,*args),),(t.residual(*args),))
                        for a,b in zip(args,before,strict=True):
                            assert_array_equal(a,b)
                    z = t.allocation(x,v)
                    self.assertLess(guard.leaf(t,x,v,z)['leaf_match'],1.e-11)

    def test_fast_schur_block_retains_the_new_order_derivative(self):
        t, x, v = tree(4)
        with dispatch_model.installed(t,'both'), canonical(t,.25):
            face_fixture(t,x,v)
            m = t.m
            a,b = x[:1].astype(complex),v[:1].astype(complex)
            b[:,2] += 1.e-25j
            derivative = guard.fast_leaf(t,a,b)[0,17].imag/1.e-25
            self.assertAlmostEqual(derivative,-m.guard_rho*(1-m.tau)*(1-m.e)*(1-m.late)*
                                   m.positive_anchor[2]*np.exp(v[0,2])/m.loss/m.qref)
            expected = SimpleNamespace(ns=27,nu=32,residual=t.residual)
            accelerated = SimpleNamespace(ns=27,nu=32,residual=lambda a,b:guard.fast_leaf(t,a,b))
            delivery_leaf_check.same(live_tree.Tree.block(accelerated,x,v,None),
                                     live_tree.Tree.block(expected,x,v,None))

    def test_metadata_is_not_a_second_inventory_or_invoice(self):
        t, x, v = tree()
        with dispatch_model.installed(t,'both'):
            before = t.allocation(x,v)
            with canonical(t,.5):
                after = t.allocation(x,v)
                self.assertGreater(dated_floor(t.m,x,v)[0],0.)
                for key in ('inv','physical','plant_stock','held','dispatch_bill','next_bonds'):
                    assert_array_equal(after[key],before[key])

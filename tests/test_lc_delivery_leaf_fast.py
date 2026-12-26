"""Exact synthetic leaf parity, with no private archives or tree solution."""
import unittest
from unittest.mock import patch
import numpy as np
from types import MethodType

from scripts.lc_evidence import (delivery_leaf_fast as fast, joint_adjust, live_cap,
                                 live_credit, live_endogenous_leaf, live_tree)


def tree():
    # Create the same vectorized allocation and terminal method chain with
    # a small artificial policy. No private controls or fitting of trees.
    t=object.__new__(live_cap.Cap)
    m=t.m=t.clock=joint_adjust.Joint(dict(s=4,label='separate'))
    t.extra,t.closure,t.consumption=False,'worker',9
    t.nu,t.ns,t.n=32,27,m.npositive
    t.fixed=np.setdiff1d(np.arange(m.nu),[3,4,7])
    t.h=np.array([-.12,.07,.05])
    t.center=m.center.copy()
    t.policy=np.random.default_rng(194).standard_normal((24,27))*1.e-4
    t.inner=MethodType(live_endogenous_leaf.conditional,t)
    t.residual=MethodType(live_credit.residual,t)
    return t


def complex_frame(x,v):
    k=60
    delta=np.eye(k,k-1)*1j*live_tree.P['step']
    X=(x[:,None,:]+delta[:,:27]).reshape(-1,27)
    V=(v[:,None,:]+delta[:,27:]).reshape(-1,32)
    return X,V


class LeafTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=tree()

    def batch(self,n):
        t=self.t
        rng=np.random.default_rng(181+n)
        x=np.tile(t.center,(n,1))
        x[:,0:4]+=rng.normal(0.,.02,(n,4))
        x[:,14:16]+=rng.normal(0.,.05,(n,2))
        x[:,18]=np.linspace(0.,.12,n)
        v=t.start(x)+rng.normal(0.,.004,(n,32))
        return x,v

    def exact(self,a,b):
        self.assertEqual(a.shape,b.shape)
        self.assertEqual(a.dtype,b.dtype)
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_array_equal(a,b)
        self.assertTrue(a.tobytes()==b.tobytes())

    def test_residual_and_all_complex_directions(self):
        for n in (1,5,84):
            x,v=self.batch(n)
            for a,b in ((x,v),complex_frame(x,v)):
                before=a.copy(),b.copy()
                self.exact(self.t.residual(a,b),fast.leaf(self.t,a,b))
                self.exact(a,before[0])
                self.exact(b,before[1])

    def test_virtual_target_omits_no_used_quantities(self):
        t=self.t
        x,v=complex_frame(*self.batch(7))
        z=t.allocation(x,v)
        cash=x.copy()
        cash[:,12:14]+=(x[:,14:16]-t.h[:2])*(z['spot']-x[:,16])[:,None]
        goal=t.start(cash)
        virtual=v[:,:-6].copy()
        virtual[:,0]=goal[:,0]
        virtual[:,19:22]=goal[:,19:22]
        full=live_tree.Tree.allocation(t,x,virtual)
        q,U,mc,entry=fast._target(t.m,x,goal,z)
        for a,b in ((q,full['q']),(U,full['U']),(mc,full['delta_MC'])):
            self.exact(a,b)
        for key,value in zip(live_cap.ROUTES,entry,strict=True):
            self.exact(full['entry_'+key],value)

    def test_inventory_credit_and_capacity_switches(self):
        t=self.t
        x,v=self.batch(6)
        x[::2,13]=t.m.p.debt_floors[2]-1.
        v[::2,17]=np.log(t.m.qref/t.m.positive_anchor[17])-.01
        v[::2,26:]=1.
        v[1::2,26:]=0.
        z=t.allocation(x,v)
        self.assertTrue((z['next_bonds'][::2,2]<t.m.p.debt_floors[2]).all())
        self.assertTrue((z['next_bonds'][1::2,2]>t.m.p.debt_floors[2]).all())
        self.assertTrue((z['inv'][::2]<0.).all())
        self.assertTrue((z['hurry']==0.).any() and (z['hurry']>0.).any())
        for a,b in ((x,v),complex_frame(x,v)):
            self.exact(t.residual(a,b),fast.leaf(t,a,b))

    def test_one_actual_allocation_and_worker_scope(self):
        t=self.t
        x,v=self.batch(4)
        with patch.object(t,'allocation',wraps=t.allocation) as calls:
            fast.leaf(t,x,v)
            self.assertEqual(calls.call_count,1)
        with patch.object(t,'closure','shared'),self.assertRaises(ValueError):
            fast.leaf(t,x,v)

    def test_original_schur_solve_at_center(self):
        t=self.t
        x=t.center[None].copy()
        v=t.start(x)
        reference=t.block(x,v,None)
        class LeafProxy:
            ns,nu=27,32
            def residual(self,a,b):
                return fast.leaf(t,a,b)
        test=live_tree.Tree.block(LeafProxy(),x,v,None)
        for a,b in zip(reference,test,strict=True):
            self.exact(a,b)


if __name__=='__main__':
    unittest.main()

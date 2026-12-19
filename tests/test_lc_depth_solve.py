import unittest
from copy import deepcopy
from dataclasses import replace

import numpy as np

from model.dsge.local_projection import LocalProjection
from scripts.lc_evidence import depth_solve_report as report

d=report.d


class TestTransientLiquidation(unittest.TestCase):
    def test_arrowhead(self):
        rng=np.random.default_rng(201016)
        n,k=d.N,d.K
        top=np.eye(k)+rng.normal(size=(k,k))*.04
        B,C,D=rng.normal(size=(3,n,k,k))*.03
        D+=np.eye(k)
        blocks=top,B,C,D
        A=np.zeros(((n+1)*k,(n+1)*k))
        A[:k,:k]=top
        for i in range(n):
            segment=slice((i+1)*k,(i+2)*k)
            A[:k,segment]=B[i]
            A[segment,:k]=C[i]
            A[segment,segment]=D[i]
        z=rng.normal(size=(n+1,k))
        np.testing.assert_allclose(d.product(blocks,z).ravel(),A@z.ravel(),atol=1e-13)
        step,info=d.direction(blocks,z)
        np.testing.assert_allclose(step.ravel(),np.linalg.solve(A,-z.ravel()),atol=1e-13)
        self.assertLess(info['linear_error'],1e-13)

    def test_subset_allocation(self):
        c=report.cross
        a=np.arange(32)
        value=np.tile(3*(a&1)+7*((a>>3)&1)+6*((a&9)==9),(16,1))
        expected=np.tile([6,0,0,10,0],(16,1))
        np.testing.assert_allclose(c.shapley(value),expected,atol=1e-14)
        with self.assertRaises(ValueError):
            c.shapley(value[:,:31])

    def test_private_deviation(self):
        m=LocalProjection()
        p=m.p
        st=replace(m.s0,inventory_prev=.1*m.c0.q)
        for sign in (-1,1):
            new=replace(m.c0,forward=(m.c0.spot+p.storage_linear+sign*.01)*
                        m.c0.gross_rate/p.inventory_survival)
            a=report.proof.deviation(p,st,new,[m.c0]*16,1e-4)
            self.assertEqual(a['improves'],sign==1)
            self.assertLess(a['error_future'],1e-13)
            self.assertAlmostEqual(a['gain'],sign*1e-6-.025*1e-8)
        with self.assertRaises(ValueError):
            report.proof.deviation(p,st,m.c0,[m.c0]*16,m.c0.q)

    def test_disjoint_terminal_innovations(self):
        class Reduced(LocalProjection):
            def adjusted(self,x):
                a=np.broadcast_to(self.positive_anchor,(len(x),self.npositive)).astype(x.dtype)
                a[:,4]+=x[:,4]-self.c0.q
                return a,np.zeros((len(x),3)),None
        m=Reduced()
        x=np.broadcast_to(m.center,(2,16,m.ns)).astype(complex)
        x[:,:,:4]=m.eps[None]*.01
        x[1,3,4]+=1j*d.H
        data=d.terminal(m,x)
        self.assertNotEqual(data['collateral'][0],data['collateral'][1])
        self.assertAlmostEqual(data['spot'][19].imag/d.H,1.)
        self.assertEqual(np.count_nonzero(data['spot'].imag),1)

    def test_bridge_and_rejection(self):
        z=report.validate(report.read(report.OUT))
        grid={r['ratio']:r for r in z['grid'] if r['draw'] is None}
        for r in (.075,.15,.154):
            self.assertTrue(grid[r]['passed'])
            self.assertTrue(grid[r]['E24']>d.s.TOL)
            self.assertFalse(grid[r]['witness']['improves'])
        for r in (.1545,.20):
            x=grid[r]
            self.assertTrue(x['target'] and x['first']['passed'] and x['second']['passed'])
            self.assertTrue(x['E24']<-d.s.TOL and x['witness']['improves'])
            self.assertFalse(x['passed'])
        self.assertFalse(grid[.075]['old_pass'])
        self.assertTrue(grid[.075]['same_state_B_bad']>0)

    def test_passing_successors_do_not_clear_parent(self):
        r=deepcopy(report.read(report.OUT))
        x=next(v for v in r['summary']['grid'] if v['draw'] is None and v['ratio']==.2)
        x['passed']=True
        r['summary']['counts']=report.totals(r['summary']['grid'])
        with self.assertRaises(ValueError):
            report.validate(r)

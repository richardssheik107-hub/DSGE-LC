from itertools import product
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_contingent_prefix as job


class ContingentPrefixTests(TestCase):
    def test_conditional_rows_preserve_technology_sign_and_group_probability(self):
        eps = np.array(list(product((-1.,1.),repeat=4)))
        m = SimpleNamespace(p=SimpleNamespace(beta=.9,gamma=(1.,2.)),
                            eps=eps,prob=np.full(16,1./16))
        z = dict(planned=np.array([2.]),consumption=np.ones((1,4)))
        f = dict(q=(2.+.3*eps[:,1])[None],consumption=np.ones((1,16,4)))
        f['consumption'][0,:,1] = np.where(eps[:,1]<0.,1.,2.)
        plan = (2.+.3*eps[:,1])[None]
        correct,original = job._conditional(m,1,z,f,plan)
        np.testing.assert_array_equal(correct,[[0.,0.]])
        np.testing.assert_allclose(original,[.10125],atol=1.e-14)
        reversed_plan = (2.-.3*eps[:,1])[None]
        wrong,_ = job._conditional(m,1,z,f,reversed_plan)
        np.testing.assert_allclose(wrong,[[.54,-.135]],atol=1.e-14)

    def fixture(self, j, axis):
        eps = np.array(list(product((-1.,1.),repeat=4)))
        p = SimpleNamespace(collateral_bar=1.,shock_persistence=[0.,0.,0.,.5],shock_scales=[1.,1.,1.,.2])
        m = SimpleNamespace(p=p,nu=26,ns=27,npositive=24,pickup_r=.09375,e=.25,late=.25,
                            flex_k=.3,u=.3,title_excluded=0.,qref=5.,eps=eps,prob=np.full(16,1./16),
                            now=.25,primitive=[.04,.02])
        t = SimpleNamespace(m=m,mode='near',extra=False,nu=32,ns=27,lam=1.,prob=np.full(8,.125))
        start = np.zeros((1,27))
        start[:,3] = .2
        lower = start.copy()
        lower[:,3] -= .4

        def native(x,z):
            n = len(x)
            y = np.zeros((n,16,27))
            y[:,:,0] = m.now*m.primitive[0]*m.eps[:,0]
            y[:,:,1] = .01*m.eps[:,1]
            y[:,:,3] = .5*x[:,3,None]+.2*m.eps[:,3]
            y[:,:,16] = 1.
            y[:,:,17] = z['planned'][:,None]
            return y

        def move(x,z):
            y = native(x,z)
            if 'menu' in z:
                y[:,:,17] += z['menu'][:,None]*m.eps[None,:,axis]
            return y[:,1::2]

        m.successors = native
        problem = SimpleNamespace(inner=t,m=m,j=j,axis=axis,arm=('demand','material')[axis],
                                  start=start,lower=lower,move=move)
        v = [np.zeros((8**i,32+int(i==j-1))) for i in range(5)]
        v[j-1][:,32] = .12
        x = [start.copy()]
        for i in range(4):
            z = dict(planned=np.full(len(x[i]),2.))
            if i==j-1:
                z['menu'] = v[i][:,32]*m.qref
            x.append(move(x[i],z).reshape(-1,27))

        def allocation(problem,s,u,menu):
            n = len(s)
            z = dict(planned=np.full(n,2.),forward=np.ones(n),spot=np.ones(n),
                     h=np.zeros((n,3)),next_bonds=np.zeros((n,4)),inv=np.zeros(n),
                     held=np.zeros(n),held_old=np.zeros(n))
            actual = dict(z,menu=menu) if menu is not None else z
            return z,actual,{},dict(strict=1.),np.zeros((n,3))

        return problem,x,v,native,allocation

    def test_both_target_clocks_and_axes_rebuild_signed_handoff(self):
        for j,axis in product((1,2),(0,1)):
            with self.subTest(j=j,axis=axis):
                problem,x,v,native,allocation = self.fixture(j,axis)
                with (patch.object(job,'_alloc',side_effect=allocation),
                      patch.object(job,'_equations',return_value={}) as equations,
                      patch.object(job.screen.timed,'transition',side_effect=lambda t,x,z:native(x,z)),
                      patch.object(job.screen.signed,'_innovation_error',return_value=0.)):
                    maxima,minima,counts,lower = job.audit(problem,x,v)
                    self.assertLess(max(maxima.values()),1.e-14)
                    self.assertAlmostEqual(minima['menu_plan'],1.4)
                    self.assertEqual(counts['edges'],32*(8**j-1)//7)
                    self.assertEqual(counts['leaves'],8**j)
                    np.testing.assert_array_equal(lower[:,17],x[j][:,17])
                    np.testing.assert_allclose(x[j][:,3]-lower[:,3],.4*sum(.5**i for i in range(j+1)))
                    self.assertEqual(equations.call_count,j)
                    x[j][0,17] += .1
                    maxima,*_ = job.audit(problem,x,v)
                    self.assertAlmostEqual(maxima['transition'],.1)

    def test_invalid_arm_and_unexpected_menu_coordinates_are_rejected(self):
        problem,x,v,*_ = self.fixture(2,1)
        problem.arm = 'demand'
        with self.assertRaisesRegex(ValueError,'designated innovation'):
            job.audit(problem,x,v)
        problem.arm = 'material'
        v[0] = np.zeros((1,33))
        with self.assertRaises(ValueError):
            job.audit(problem,x,v)

    def test_signed_equation_rebuild_uses_local_zero_deferral_and_both_menu_rows(self):
        problem,*_ = self.fixture(1,1)
        m = problem.m
        m.p.beta,m.p.gamma = 1.,(1.,1.,1.,1.)
        m.pref,m.other,m.mix,m.ded = 2.,np.ones(3),np.ones(3),1.
        m.c0 = SimpleNamespace(q=1.,spot=1.)
        problem.inner.volume,problem.inner.unit = 1.,1.
        m.conditions = lambda *a: np.zeros((1,26))
        out = np.zeros((1,33))
        problem.equations = lambda *a,**kw: out
        z = dict(q=np.ones(1),planned=np.array([2.]),consumption=np.ones((1,4)),
                 bond_price=np.ones(1),inv=np.zeros(1),space=np.zeros((1,6)),mult=np.zeros((1,6)),
                 h=np.zeros((1,3)),forward=np.ones(1))
        plan = (2.+.3*m.eps[:,1])[None]
        f = dict(q=plan[0].copy(),consumption=np.ones((16,4)))
        value = np.ones((1,3))

        def orders(m,x,current,future):
            for allocation in (current,future):
                for key in ('backlog','defer'):
                    np.testing.assert_array_equal(allocation[key],np.zeros_like(allocation['q']))
            return np.zeros(1),np.zeros(1),{}

        r,c = job.screen.risk,job.screen.credit
        with (patch.object(r,'pricing',return_value=(value,np.zeros_like(value),np.ones((1,16,3))/16)),
              patch.object(r.src,'values',return_value=value),
              patch.object(c,'debt',return_value=(np.zeros(1),np.zeros(1),np.zeros(1),0.)),
              patch.object(r,'intervals',return_value=(np.zeros((1,3)),{})),
              patch.object(c.base,'carry',return_value=(np.zeros(1),{})),
              patch.object(job.old,'_orders',side_effect=orders)):
            def check():
                return job._equations(problem,np.zeros((1,27)),z,dict(z,menu=np.array([.3])),
                                      np.zeros((16,27)),f,f,plan)

            self.assertLess(max(check().values()),1.e-14)
            out[0,32] = .02
            self.assertAlmostEqual(check()['menu_plan_raw'],.02)
            self.assertAlmostEqual(check()['menu_plan_scaled'],.02)
        self.assertNotIn('defer',z)
        self.assertNotIn('backlog',f)

"""Synthetic recipe audit tests independent of the candidate solver."""
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import (dispatch_model, dispatch_pool_model, dispatch_recipe_audit as audit)
from tests.test_lc_dispatch_pool_accounts import children, system
from tests.test_lc_dispatch_pool_local import setup


def at_minus_one(t, x, v):
    """Construct the harmonic endpoint via its distinct square-root formula."""
    z = t.allocation(x,v)
    m,p = t.m,t.m.p
    s,c,n = p.alpha_s,p.alpha_c,p.labor_share
    f,L = z['ds'],z['picked']
    f0,N0 = m.c0.flexible,m.c0.labor_d
    L0 = m.c0.commitment*(1.-(1.-m.loss)*m.pickup_r)
    A = (f/f0)**(s/(s+c))*(L/L0)**(c/(s+c))
    nd = np.sqrt(N0*z['nd']*A)
    D = ((s+c)/A+n*N0/nd)/(s+c+n)
    revenue = z['flex_price']*f*D*A/s
    base = p.ab*p.fixed_factor**p.phi*f0**s*L0**c*N0**n
    yb = base*D**(-(s+c+n))
    pb = revenue/yb
    output = yb*pb**p.epsilon/z['omega']
    y0 = (1.-z['omega'])*output*z['p0']**(-p.epsilon)
    n0 = y0/p.a0
    nw = nd+n0+z['q']/p.al
    worker = z['w']*(nw-z['nw'])/z['bond_price']
    downstream = (revenue-z['pb']*z['yb']-z['w']*(nd-z['nd']))/z['bond_price']
    bonds = z['next_bonds']+np.column_stack((worker,worker*0.,downstream,-worker-downstream))
    return dict(z,nd=nd,n0=n0,nw=nw,yb=yb,y0=y0,pb=pb,output=output,
                raw_bond_sum=z['raw_bond_sum']+worker+downstream,next_bonds=bonds,
                pool_marginal_l=c*revenue/(L*A*D))


class RecipeAudit(TestCase):
    def test_off_solution_static_reconstruction_and_zero_endpoint(self):
        t,x,v = system(0.,n=3)
        t.r = 0.
        v[:,0] += [.023,-.019,.015]
        v[:,3] += [-.006,.012,.018]
        v[:,7] += .01
        zero = t.allocation(x,v)
        self.assertGreater(float(abs(zero['raw_bond_sum']).max()),.001)
        self.assertLess(max(audit.static(t,x,v,zero).values()),2.e-12)
        candidate = at_minus_one(t,x,v)
        t.r = -1.
        self.assertGreater(float(abs(candidate['nd']-zero['nd']).max()),1.e-5)
        self.assertLess(max(audit.static(t,x,v,candidate).values()),2.e-12)
        assert_allclose(candidate['pool_marginal_l'],zero['pool_marginal_l'],atol=1.e-13)
        false_value = t.m.p.alpha_c*candidate['yb']*candidate['pb']/candidate['picked']
        false = dict(candidate,pool_marginal_l=false_value)
        self.assertGreater(audit.static(t,x,v,false)['recipe_l_primal'],1.e-5)

    def test_static_faults_are_caught_individually(self):
        t,x,v = system(0.,n=3)
        v[:,0] += [.021,-.016,.026]
        z = at_minus_one(t,x,v)
        t.r = -1.
        for key in ('yb','pb','nd','nw','y0','output','pool_use','pool_marginal_f','queue_shadow'):
            bad = dict(z,**{key:z[key]+.003})
            self.assertGreater(audit.static(t,x,v,bad)['recipe_'+key],.0029)
        for j,owner in enumerate('WIDF'):
            bad = dict(z,next_bonds=z['next_bonds'].copy())
            bad['next_bonds'][0,j] += .004
            self.assertGreater(audit.static(t,x,v,bad)['E33.budget_'+owner],.001)

    def test_small_nonzero_curvature_and_primal_derivatives(self):
        t,_,_ = system(0.,n=1)
        m = t.m
        f,L,N = (np.array([1.2]),np.array([.85]),np.array([.92]))
        y0,*slopes0 = audit._technology(m,0.,f,L,N)
        y1,*slopes1 = audit._technology(m,-1.e-13,f,L,N)
        assert_allclose(y1,y0,rtol=1.e-12)
        assert_allclose(slopes1,np.asarray(slopes0)[:,None],rtol=1.e-12)
        values = [f,L,N]
        y,*slopes = audit._technology(m,-.5,*values)
        for i in range(3):
            p,q = values.copy(),values.copy()
            p[i],q[i] = p[i]*np.exp(1.e-5),q[i]*np.exp(-1.e-5)
            rise = audit._technology(m,-.5,*p)[0]-audit._technology(m,-.5,*q)[0]
            assert_allclose(rise/(2.e-5*y),slopes[i],rtol=1.e-9)

    def test_buyer_kernel_uses_all_sixteen_children(self):
        t,x,v = system(0.,n=2)
        t.r = 0.
        z = t.allocation(x,v)
        eight = children(t,x,v,z)
        full = {k:np.repeat(a,2,axis=0) for k,a in eight.items()}
        order,queue,carry = audit._orders(t,x,z,eight)
        a,b = t.order_rows(x,z,full,False)
        assert_allclose([order,queue],[a,b],atol=1.e-13)
        assert_allclose(audit._orders(t,x,z,full),[order,queue,carry],atol=1.e-13)
        full['pool_marginal_l'] *= .4
        full['pb'] *= 1.4
        assert_allclose(audit._orders(t,x,z,full),[order,queue,carry],atol=1.e-13)
        full['consumption'][::2,2] *= 1.2
        changed = audit._orders(t,x,z,full)
        self.assertGreater(max(abs(changed[1]-queue)),1.e-4)
        assert_allclose(changed[2],carry,atol=1.e-13)

    def test_original_leaf_rows_and_bad_scaling(self):
        core,x,v = setup(2)
        v[:,0] += [-.013,.019]
        with dispatch_model.installed(core,'both'), dispatch_pool_model.installed(core,0.) as t:
            t.r = 0.
            errors = audit.leaf(t,x,v)
            self.assertLess(errors['leaf_match'],2.e-12)
            self.assertGreater(errors['leaf_quantity'],1.e-5)
            true = t.residual

            def wrong(x,v,child=None,scaled=True):
                rows = true(x,v,child,scaled)
                if scaled:
                    rows[:,2] += .002
                return rows

            with patch.object(t,'residual',side_effect=wrong):
                self.assertAlmostEqual(audit.leaf(t,x,v)['leaf_match'],.002)


if __name__=='__main__':
    main()

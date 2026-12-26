"""Pure synthetic counterexamples for the two #518 dispatch relaxations."""
import unittest
from itertools import product
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import delivery_dispatch_envelope as env
from tests.test_lc_delivery_capacity_branches import artificial


def log_ratio(q):
    return np.log(q[0])-np.log(q[1])


def enumerate_vertices(owned,toll,limit,fixed):
    """Independently set all but one free coordinate to lower or upper endpoints."""
    n = 2 if fixed else 3
    total = sum(owned[:n])
    values = []
    for free in range(n):
        other = [k for k in range(n) if k!=free]
        for bits in product((0.,1.),repeat=n-1):
            z = np.zeros(n)
            z[other] = limit[other]*bits
            z[free] = total-z.sum()
            if 0.<=z[free]<=limit[free]:
                values.append(log_ratio(z+toll[:n]))
    return min(values),max(values)


def example(reverse=False):
    own = np.array([[1.,3.,1.]])
    toll = np.ones_like(own)
    slots = np.array([[3.,3.,2.]])
    pressure = np.array([[3.,0.]])
    if reverse:
        own=own[:,[1,0,2]]
        pressure=pressure[:,::-1]
    m=SimpleNamespace(usable=1.,slopes=np.array([3.,3.,2.]),A=1.,c0=SimpleNamespace(q=1.))
    return m,own,toll,slots,pressure,np.array([log_ratio(own[0]+toll[0])])


class DispatchTests(unittest.TestCase):
    def test_extrema_equal_independent_plane_intersections(self):
        rng=np.random.default_rng(518)
        limit=rng.uniform(.1,3.,size=(40,3))
        owned=limit*rng.random(limit.shape)
        toll=rng.uniform(.01,.3,size=limit.shape)
        for fixed in (True,False):
            actual=env.bounds(owned,toll,limit,fixed)
            expected=np.array([enumerate_vertices(a,b,c,fixed) for a,b,c in zip(owned,toll,limit)])
            np.testing.assert_allclose(actual['lower'],expected[:,0],atol=1.e-13,rtol=0.)
            np.testing.assert_allclose(actual['upper'],expected[:,1],atol=1.e-13,rtol=0.)

    def test_salt_and_changing_parent_expand_support_without_moving_toll(self):
        _,o,t,c,_,base=example()
        f=env.bounds(o,t,c,True)
        a=env.bounds(o,t,c,False)
        for bounds,scale in ((f,4.),(a,16.)):
            both=env.compare(bounds,bounds,base,(0.,0.),True)
            self.assertAlmostEqual(both['upper'][0],np.log(scale))
            self.assertAlmostEqual(both['lower'][0],-np.log(scale))
        low=(-.8,-.7)
        self.assertFalse(env.compare(f,f,base,low,False)['compatible'][0])
        self.assertTrue(env.compare(f,f,base,low,True)['compatible'][0])
        high=(1.8,1.9)
        self.assertFalse(env.compare(f,f,base,high,False)['compatible'][0])
        self.assertTrue(env.compare(a,a,base,high,False)['compatible'][0])
        # A fully empty own cell still ships its fixed toll output.
        self.assertAlmostEqual(a['lower'][0],-np.log(4.))

    def test_initial_rent_is_not_a_free_cost_reduction(self):
        for reverse in (False,True):
            args=example(reverse)
            sign=1. if reverse else -1.
            # At the original capacity boundary the one-sided rent supports a zero wedge.
            old=env.split_cost(*args,(0.,0.))
            self.assertTrue(old['eligible'][0])
            self.assertAlmostEqual(old['absolute'][0],0.)
            target=-sign*np.log(2.)
            result=env.split_cost(*args,(target,target))
            self.assertAlmostEqual(result['sc_owned'][0],2.)
            self.assertAlmostEqual(result['signed'][0],3.*sign)
            self.assertAlmostEqual(result['target'][0],target)
            self.assertGreater(result['lower_bound'][0],2.99)
            self.assertLessEqual(result['lower_bound'][0],result['absolute'][0])

    def test_unequal_routes_and_closest_feasible_target(self):
        # Different line sizes, toll quantities, marginal slopes and pressures.
        # The marginal difference is 2.5*x-2 and own sc initially equals .8.
        m=SimpleNamespace(usable=.8,slopes=np.array([4.,2.,1.]),A=2.,c0=SimpleNamespace(q=1.))
        o=np.array([[.8,2.2,1.]])
        t=np.array([[.4,.2,.3]])
        slots=np.array([[2.,4.,2.]])
        rho=np.array([[.8,.3]])
        args=m,o,t,slots,rho,np.array([np.log(.5)])
        result=env.split_cost(*args,(np.log(1.6),np.log(2.)))
        self.assertTrue(result['eligible'][0])
        self.assertAlmostEqual(result['sc_owned'][0],1.2)
        self.assertAlmostEqual(result['mica_owned'][0],1.8)
        self.assertAlmostEqual(result['signed'][0],-1.)
        self.assertAlmostEqual(result['target'][0],np.log(1.6))
        # Check the tilted cost level directly on the whole feasible split.
        x=np.linspace(0.,1.6,401)
        tonnes=np.column_stack((x,3.-x))
        curve=.5*slots[:,:2]*m.slopes[:2]*(tonnes/slots[:,:2]-.5)**2
        cost=(curve+rho*tonnes).sum(axis=1)+x*result['signed'][0]
        self.assertAlmostEqual(x[cost.argmin()],1.2)
        original=env.split_cost(*args,(-.03,.2))
        self.assertAlmostEqual(original['absolute'][0],0.)
        self.assertAlmostEqual(original['sc_owned'][0],.8)

    def test_exact_endpoint_tolerance_and_ineligible_mask(self):
        args=example()
        _,o,t,c,_,base=args
        f=env.bounds(o,t,c,True)
        upper=(f['upper']-base)[0]
        target=upper+env.EPS/2.
        near=env.compare(f,f,base,(target,target),False)
        self.assertEqual(near['status'][0],'uncertain')
        self.assertFalse(near['compatible'][0])
        far=env.split_cost(*args,(upper+1.,upper+2.))
        self.assertFalse(far['eligible'][0])
        self.assertTrue(np.isnan(far['absolute'][0]))
        edge=env.split_cost(*args,(upper,upper))
        self.assertTrue(edge['at_upper'][0])
        self.assertAlmostEqual(edge['signed'][0],-5.)
        tiny=env.split_cost(*args,(env.EPS/2.,env.EPS))
        self.assertGreater(tiny['absolute'][0],.99)
        self.assertEqual(tiny['lower_bound'][0],0.)

    def test_singleton_and_inconsistent_physical_capacity(self):
        m,o,t,c,r,_=example()
        o[:,:2]=c[:,:2]
        singleton=env.split_cost(m,o,t,c,r,np.zeros(1),(0.,0.))
        self.assertTrue(singleton['at_lower'][0] and singleton['at_upper'][0])
        self.assertEqual(singleton['absolute'][0],0.)
        o[0,0]+=env.EPS/2.
        invalid=env.bounds(o,t,c,True)
        self.assertFalse(invalid['valid'][0])
        self.assertEqual(env.compare(invalid,invalid,np.zeros(1),(0.,0.),True)['status'][0],'uncertain')

    def test_ordered_parent_child_api_and_fixed_totals(self):
        tree,x,v,y,u=artificial()
        result=env.independent(tree,x,v,y,u,(-.01,.02))
        self.assertEqual(result['actual'].shape,(2,8))
        for key in env.SCENARIOS:
            self.assertEqual(result[key]['compatible'].shape,(2,8))
            self.assertTrue(np.all(result[key]['lower']<=result['actual']+1.e-12))
            self.assertTrue(np.all(result[key]['upper']>=result['actual']-1.e-12))
        self.assertTrue(result['wedge']['eligible'].all())
        np.testing.assert_array_equal(result['wedge']['eligible'],result['fixed_salt_child']['compatible'])
        with self.assertRaises(ValueError):
            env.independent(tree,x,v,y[::-1],u[::-1],(-.01,.02))
        with self.assertRaises(ValueError):
            env.independent(tree,x,v,y,u,(.1,-.1))


if __name__=='__main__':
    unittest.main()

"""Independent first-order settlement, coverage and geometry checks on synthetic data."""
import unittest
from itertools import permutations

import numpy as np

from model.dsge import linear_re as lr
from scripts.lc_evidence import contract_hedge as ch, position_capacity as cap


def face_bounds(center,T,b):
    """Enumerate ellipse tangencies and intersections with equal-exposure rays.

    This uses neither the hexagon-distance bisection nor the dual search.
    A minimum away from the origin occurs on a smooth face or at a tie.
    """
    def exposure(h):
        return max(abs(h[0]),abs(h[1]),abs(h.sum()))

    inv = np.linalg.inv(T@T.T)
    d = center@inv@center-b*b
    values = [0.] if d<=0. else []
    for n in np.array([[1.,0.],[0.,1.],[1.,1.]]):
        step = T@(T.T@n)*(b/np.linalg.norm(T.T@n))
        values.extend([exposure(center-step),exposure(center+step)])
        ray = np.array([-n[1],n[0]])
        roots = np.roots([ray@inv@ray,-2*ray@inv@center,d])
        values.extend(exposure(ray*z.real) for z in roots if abs(z.imag)<1.e-10)
    return min(values),max(values)


def independent_columns(m):
    # Derive the actual 16 state innovations from the parent kernel itself,
    # then add a separate fair sign to the payoff only.
    center = m.center[None].copy()
    center[:,m.hslice] = 0.
    a = m.recover(center,m.positive_anchor[None],np.zeros((1,3)))
    states = m.successors(center,a)[0]
    states -= m.prob@states
    sol = lr.solve_linear(m,(0.,0.))
    y = (states/m.scale)@sol['policy'].T
    spot = y[:,4]*m.c0.spot
    sigma = np.sqrt(m.prob@(spot**2))
    signs = states[:,:4]/m.p.shock_scales
    full = np.column_stack([np.vstack([signs,signs]),np.repeat([1.,-1.],len(signs))])
    p = np.tile(m.prob/2,2)
    g = np.array(m.p.gamma[1:])
    annuity = -g*(1.-m.p.beta)/m.c0.consumption[1:]
    baseline = np.tile(-g*y[:,8:11],(2,1))

    def implied(signal):
        # Solve kappa = cov_j(0) + marginal_j h_j Var(payoff) for all
        # three agents by clearing bonds and the single futures contract.
        payoff = sigma*(full@signal)
        base = (p*payoff)@baseline
        var = p@(payoff**2)
        common = (base/annuity).sum()/(1./annuity).sum()
        h = (common-base)/(var*annuity)
        return h,common

    return full,p,np.tile(spot,2),sigma,implied


class Quantities(unittest.TestCase):
    def test_one_sided_depth_and_clearing(self):
        h = np.array([[-4.,2.],[2.,5.],[3.,-7.],[-1.,-2.],[0.,0.]])
        full = np.column_stack([h,-h.sum(1)])
        required = np.array([4.,7.,7.,3.,0.])
        np.testing.assert_allclose(cap.depth(h),required)
        np.testing.assert_allclose(cap.depth(-h),required)
        np.testing.assert_allclose(np.abs(full).sum(1)/2,required)
        for j in permutations(range(3),2):
            np.testing.assert_allclose(cap.depth(full[:,j]),required)

    def test_exclude_expiring_contract_and_reject_incomplete_strip(self):
        month = '2024-12'
        strip = [dict(contract=f'LC25{i:02d}',open_interest=10+i) for i in range(1,12)]
        old = dict(contract='LC2412',open_interest=5000)
        np.testing.assert_array_equal(cap.board([old]+strip[::-1],month),np.arange(11,22))
        np.testing.assert_array_equal(cap.board(strip,month),np.arange(11,22))
        for bad in [strip[1:],strip+[strip[0]],strip[:-1]+[dict(contract='LC2511',open_interest=1.5)]]:
            with self.assertRaises(ValueError):
                cap.board(bad,month)

    def test_relaxed_history_exact_by_permutations(self):
        caps = np.array([2.,1.,4.])
        need = np.array([[1.,2.,4.],[4.,1.,3.],[.8,2.,7.]])
        aligned,free = cap.limits(need,caps)
        target = [max(min(choice/path) for choice in permutations(caps)) for path in need]
        np.testing.assert_allclose(free,target)
        np.testing.assert_allclose(aligned,[.5,.5,.5])
        np.testing.assert_array_equal(free>=1.,[True,False,False])


class Bounds(unittest.TestCase):
    def test_centered_proxy_is_distinct_from_independent_mismatch(self):
        x = np.array([-1.,1.,-1.,1.])
        z = np.array([-1.,-1.,1.,1.])
        for a in [-.25,.85,1.15]:
            b = .3
            g = ch.geometry(4.+x,2.+a*x+b*z)
            self.assertAlmostEqual(g['a'],a)
            self.assertAlmostEqual(g['b'],b)
            self.assertAlmostEqual(g['gain'],a/(a*a+b*b))
            self.assertAlmostEqual(g['rho'],(a-1.)/np.hypot(a-1.,b))
            self.assertAlmostEqual(g['independent'],1./(1.+(a-1.)**2+b*b))
            self.assertNotAlmostEqual(g['independent'],g['gain'])
        with self.assertRaises(ValueError):
            ch.geometry(np.ones(len(x)),z)
        with self.assertRaises(ValueError):
            ch.geometry(x,3.+x)

    def test_exact_bounds_include_zero_and_nonsmooth_faces(self):
        w = np.sqrt(2.)
        for center,b,low,high in [([3.,1.],.3,4.-.3*w,4.+.3*w),
                                  ([3.,-3.],.5,3.-.5/w,3.+.5),
                                  ([.3,-.4],.6,0.,1.),
                                  ([1.,1.],0.,2.,2.)]:
            x = np.array(center)
            v,y,z = ch.robust(x,np.eye(2),b)
            self.assertLessEqual(np.linalg.norm(v),b+1.e-11)
            np.testing.assert_allclose(x+v,y,atol=1.e-12)
            self.assertAlmostEqual(cap.depth(y),low,places=9)
            self.assertAlmostEqual(z['low'],low,places=9)
            self.assertAlmostEqual(z['high'],high,places=9)
            self.assertLess(z['gap'],2.e-9)
        with self.assertRaises(ValueError):
            ch.robust(np.ones(2),np.ones((2,4)),1.)

    def test_tilted_ellipse_and_orthogonal_invariance(self):
        T = np.array([[1.,2.,0.,0.],[.5,-.3,-.9,0.]])
        O = np.array([[1.,-1.,0.,0.],[1.,1.,0.,0.],[0.,0.,1.,-1.],[0.,0.,1.,1.]])/np.sqrt(2.)
        for x,b in [(np.array([2.,1.]),.7),(np.array([.1,-1.]),.15),(np.array([-.4,.2]),1.)]:
            expected = face_bounds(x,T,b)
            for matrix in (T,T@O):
                v,y,z = ch.robust(x,matrix,b)
                np.testing.assert_allclose(y,x+matrix@v,atol=1.e-11)
                np.testing.assert_allclose([z['low'],z['high']],expected,rtol=0.,atol=2.e-9)


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ch.fa.Materials('same_all_peak_4','joint',True)
        s,p,spot,sigma,implied = independent_columns(cls.m)
        cls.signs,cls.prob,cls.sigma = s,p,sigma
        cls.e = (spot*p)@s/sigma
        cls.implied = staticmethod(implied)
        cls.native,cls.price_cov = implied(cls.e)
        cls.caps = np.linspace(.05,4.,15)
        proxy = {}
        for name,a,b in [('short',1.1,.1),('extended',.9,.32),('all',.8,.45)]:
            proxy[name+'/real/close10/vwap'] = dict(a=a,b=b,gap=np.hypot(a-1.,b))
        cls.proxy = proxy
        cls.item = ch.compute('same_all_peak_4_reserve',dict(hedge=cls.native),proxy,
                              {k:cls.caps for k in cap.PLAN['scenarios']})

    def test_native_policy_uses_the_actual_state_kernel(self):
        self.assertEqual(self.signs.shape,(32,5))
        self.assertEqual(len(np.unique(self.signs,axis=0)),32)
        np.testing.assert_allclose(abs(self.signs),1.,atol=1.e-13)
        np.testing.assert_allclose(self.signs.T@(self.prob[:,None]*self.signs),np.eye(5),atol=1.e-13)
        self.assertLess(self.native[0],0.)
        self.assertGreater(self.native[1],0.)
        self.assertAlmostEqual(self.native.sum(),0.)
        self.assertAlmostEqual(self.sigma,self.item['sd']*self.m.c0.spot,places=12)
        np.testing.assert_allclose(self.item['spot_direction'],self.e[:4],rtol=0.,atol=1.e-11)
        self.assertAlmostEqual(self.item['native_audit']['covariance'],self.price_cov,places=14)
        self.assertAlmostEqual(self.item['native'],abs(self.native).sum()/(2*self.m.c0.q),places=9)

    def test_all_covariances_using_direct_zero_holding_endowments(self):
        # No use of R, T, the contract signal optimizer or adjusted old positions
        # when inferring the three holdings and the common marginal valuation.
        for label,record in self.item['results'].items():
            g = self.proxy[label+'/real/close10/vwap']
            for name,data in record['methods'].items():
                w = np.array(data['signal'])
                h,kappa = self.implied(w)
                np.testing.assert_allclose(h/self.m.c0.q,data['position'],rtol=0.,atol=2.e-9)
                self.assertAlmostEqual(kappa,data['audit']['covariance'],places=14)
                self.assertAlmostEqual(cap.depth(h[:2])/self.m.c0.q,data['need'],places=9)
                self.assertGreater(data['audit']['slack'],0.)
                self.assertLess(data['audit']['cov_gap'],1.e-7)
                self.assertAlmostEqual(w[3],0.,places=10)
                a,b = (1.,g['gap']) if name=='independent' else (g['a'],g['b'])
                self.assertAlmostEqual(self.e@w,a,places=10)
                self.assertAlmostEqual(np.linalg.norm(w-a*self.e),b,places=9)
                if label=='extended':
                    self.assertEqual(data['cover']['next'],sum(self.caps>=data['need']))

    def test_projected_columns_and_attainable_extremes(self):
        R = np.column_stack([self.implied(t)[0][:2] for t in np.eye(5)[:4]])
        np.testing.assert_allclose(R,self.item['R'],rtol=0.,atol=1.e-9)
        T = np.asarray(self.item['projection'])
        np.testing.assert_allclose(T@self.e[:4],0.,atol=1.e-11)
        np.testing.assert_allclose(T[:,3],0.,atol=1.e-11)
        self.assertEqual(np.linalg.matrix_rank(T),2)
        for label,record in self.item['results'].items():
            g = self.proxy[label+'/real/close10/vwap']
            a,b = g['a'],g['b']
            scale = (a*a+b*b)*self.m.c0.q
            base,loading = a*self.native[:2]/scale,T/scale
            expected = face_bounds(base,loading,b)
            np.testing.assert_allclose([record['low'],record['high']],expected,rtol=0.,atol=1.e-8)
            self.assertAlmostEqual(record['low'],record['methods']['minimum']['need'],places=8)
            self.assertLess(record['dual_gap'],2.e-9)
            peak = []
            for u in np.vstack([loading,-loading,loading.sum(0),-loading.sum(0)]):
                v = b*u/np.linalg.norm(u)
                self.assertAlmostEqual(v@self.e[:4],0.,places=10)
                self.assertAlmostEqual(v[3],0.,places=10)
                h,_ = self.implied(a*self.e+np.r_[v,0.])
                peak.append(np.max(abs(h))/self.m.c0.q)
            self.assertAlmostEqual(max(peak),record['high'],places=8)

    def test_nonidentifying_zero_payoff_rejected(self):
        for w,sigma in [(np.zeros(5),self.sigma),(self.e,0.),(self.e,np.nan)]:
            with self.assertRaises(ValueError):
                ch.verify(self.m,self.native[:2],w,sigma)

    def test_wrong_sign_or_unchanged_hedge_fails_repricing(self):
        with self.assertRaises(ValueError):
            ch.verify(self.m,-self.native[:2],self.e,self.sigma)
        with self.assertRaises(ValueError):
            ch.verify(self.m,self.native[:2],self.e+np.array([0.,0.,0.,0.,.6]),self.sigma)
        with self.assertRaises(ValueError):
            ch.verify(self.m,self.native[:2],self.e+np.array([0.,0.,0.,.1,0.]),self.sigma)


if __name__=='__main__':
    unittest.main()

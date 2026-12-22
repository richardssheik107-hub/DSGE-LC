"""Portable checks of fixed chart construction, transitions, and archived support."""
from types import SimpleNamespace
import copy
import unittest

import numpy as np

from scripts.lc_evidence import wealth_atlas_review as review
from scripts.lc_evidence.record import read

ex = review.ex
atlas = ex.atlas
centers = atlas.centers
wt = atlas.wt


def sparse(side):
    """Two tapes of coefficients suffice to test different settlement origins."""
    p = SimpleNamespace(beta=.99,ramp_weights=[.3,.65])
    c = np.array([1.,.002,.08,.006])
    d = centers.shift_vector(c,p.beta)*side
    current = SimpleNamespace(spot=1.+.001*side,consumption=c+(1-p.beta)*d)
    m = SimpleNamespace(dim=18,base=np.zeros(21),widths=np.ones(21),k0=1.,p=p,
                        hslice=slice(14,16),findex=16,positive_anchor=np.ones(20),
                        npositive=20,c0=current,qref=1.,pref=1.,change=1.,kI=1.,chi=2.,theta=.2)
    m.base[6] = 1.
    m.base[11:14] = [-.05,-.10,-.05]+d[:3]
    m.base[14:16] = [.01+.02*side,-.08+.03*side]
    m.base[16] = current.spot
    m.positive_anchor[4] = current.spot
    m.positive_anchor[7:11] = current.consumption
    m.real = [np.zeros((20,len(wt.js.indices(i)))) for i in range(1,7)]
    m.hedges = [np.zeros((2,len(wt.js.indices(i)))) for i in range(1,6)]
    m.real[0][8:11,0] = [.1,.2,-.3]
    m.real[0][4,11] = .003+.001*side
    m.real[1][4,-1] = .005
    m.real[3][4,-1] = -.0005
    m.hedges[1][0,-1] = .002*side
    return m


class AtlasTests(unittest.TestCase):
    def test_projection_partition_and_both_sides(self):
        s = np.array([-1.,-.75,-.5,-.25,0.,.25,.5,.75,1.])
        f = atlas.shares(s)
        np.testing.assert_array_equal(f,f[::-1][:,[0,2,1]])
        np.testing.assert_array_equal(f[:,0],[0.,0.,.5,1.,1.,1.,.5,0.,0.])
        wide = atlas.shares(np.linspace(-2.,2.,1001))
        self.assertGreaterEqual(float(wide.min()),0.)
        np.testing.assert_allclose(wide.sum(axis=1),1.,atol=1.e-15)
        a,b,c = [wt.Rule(sparse(k)) for k in [0,1,-1]]
        rule = atlas.Atlas(a,b,c)
        x = np.tile(a.base,(len(s),1))
        x[:,11:14] += s[:,None]*(b.base[11:14]-a.base[11:14])
        x[:,0] = .025
        x[:,14] += .04
        x[:,16] += .002
        np.testing.assert_allclose(atlas.scores(a.m,x),s,atol=1.e-15)
        y,h,e = rule.adjusted(x)
        self.assertLess(float(np.max(abs(e))),1.e-12)
        for i,row in enumerate(x):
            np.testing.assert_allclose(np.r_[y[i],h[i]],review.directional(rule,row),
                                       atol=2.e-13,rtol=0.)
        for k,idx in [(a,4),(b,8),(c,0)]:
            u,v,_ = k.adjusted(x[idx:idx+1])
            np.testing.assert_allclose(y[idx],u[0],atol=1.e-14,rtol=0.)
            np.testing.assert_allclose(h[idx],v[0],atol=1.e-14,rtol=0.)

    def test_worker_wealth_changes_labor_supply(self):
        for name in centers.PLAN['versions']:
            original = centers.prior.reference(name)
            points = []
            for side in centers.PLAN['sides']:
                new = centers.reference(name,side)
                points.append(new.s0.bonds)
                self.assertEqual(new.p,original.p)
                for k in ('change','theta','kI','chi','qref','pref'):
                    self.assertEqual(getattr(new,k),getattr(original,k))
                self.assertNotEqual(new.c0.wage,original.c0.wage)
                self.assertAlmostEqual(sum(new.s0.bonds),0.)
                self.assertLess(new.stationary_check(dict(holdings=np.zeros(3))),1.e-10)
                self.assertGreater(min(new.s0.bonds[:3]-new.p.debt_floors),0.)
            np.testing.assert_allclose(np.mean(points,axis=0),original.s0.bonds,atol=1.e-14)

    def test_shifted_pool_cashflow_jets_against_original_budget(self):
        eng = centers.engine('pool','borrow')
        m = eng.Jets().policy
        self.assertGreater(max(abs(m.offset)),1.e-9)
        ctx = eng.state_terms(m,2)
        self.assertLess(max(abs(v.v[0]) for v in ctx['nxt']),1.e-12)
        for j in [0,1,2,3,4,10,11,12,15,16]:
            v = np.zeros(m.dim,dtype=complex)
            v[j] = 1.e-20j
            x = m.base.astype(complex)
            x[eng.KEEP] += v[:-1]*m.widths[eng.KEEP]
            y = m.positive_anchor*(1+m.real[0]@v)
            h = np.r_[m.base[14:16],-sum(m.base[14:16])]
            z = m.recover(x[None],y[None],h[None])
            settled = z['next_bonds'][0,1:3]+x[14:16]*(m.c0.spot-z['forward'][0])
            amounts = settled.imag/(1.e-20*m.widths[12:14])
            series = [v.v[1+j] for v in ctx['nxt'][11:13]]
            np.testing.assert_allclose(series,amounts,atol=2.e-12,rtol=0.)

    def test_scenario_prefixes_and_switches(self):
        now = dict(ex.tapes())
        old = dict(ex.old_dual.tapes())
        ratios = dict(atlas.runs.tapes())
        for cur,earlier in [('constant',old['matched']),('turn34',ratios['turn']),
                            ('turn68',old['reverse68']),('release',old['random60'])]:
            np.testing.assert_array_equal(now[cur][:,:96],earlier)
        cy = now['cycle']
        np.testing.assert_array_equal(cy[:,:60],old['reverse68'][:,:60])
        np.testing.assert_array_equal(cy[:,60:66],15-cy[:,54:60])
        np.testing.assert_array_equal(cy[:,66:],15-cy[:,60:-6])
        self.assertFalse(np.array_equal(now['fresh'],ratios['fresh']))
        self.assertTrue(all(t.min()==0 and t.max()==15 and t.shape==(16,120)
                            for t in now.values()))

    def test_residual_implies_relative_consumption_bound(self):
        for gamma in [1.,2.]:
            for price,mean in [(.98,1.),(1.,.98),(.99,.99)]:
                d = review.euler_bound(price,mean,gamma)
                high = (1+d)/(1-d)
                self.assertAlmostEqual(max(price,mean)/min(price,mean),high**gamma)

    def test_euler_identity_in_moving_overlap(self):
        pri = np.array([.991,.993])
        c = np.array([.004,.0041])
        future = np.array([[.0041,.0042],[.0039,.004]])
        now = np.array([.6,.4])
        after = np.array([[.5,.5],[.5,.5]])
        result = review.parts.parts(pri,c,future,now,after,.99,2)
        actual = pri@now-.99*np.mean((c@now/(future*after).sum(axis=1))**2)
        self.assertAlmostEqual(result.sum(),actual)
        self.assertGreater(min(abs(result)),0.)
        same = np.tile(now,(2,1))
        fixed = review.parts.parts(pri,c,future,now,same,.99,2)
        self.assertAlmostEqual(fixed[2],0.)

    def test_public_trace_and_negative_controls(self):
        v = review.validate(read(review.OUT))
        for group in v['cases'].values():
            s = group['cases']['constant']['trace']
            self.assertTrue(all(k>0 for k in s['visits']))
            self.assertEqual(s['branches'],s['states']*16)
            self.assertEqual(s['transitions'],s['states']-16)
            self.assertEqual(s['states']+s['remaining'],16*120)
            self.assertEqual(group['cases']['constant']['windows'][1]['count'],16*96)
        d = copy.deepcopy(v)
        stop = d['cases']['split']['cases']['constant']['stops'][0]
        self.assertEqual(stop['owner'],'W')
        stop['hits'] = []
        with self.assertRaises(ValueError):
            review.validate(d)
        a = copy.deepcopy(v)
        a['cases']['pool']['cases']['cycle']['trace']['transitions'] -= 1
        with self.assertRaises(ValueError):
            review.validate(a)
        b = copy.deepcopy(v)
        z = b['cases']['split']['cases']['constant']
        z['accepted'] = not z['accepted']
        with self.assertRaises(ValueError):
            review.validate(b)
        c = copy.deepcopy(v)
        c['cases']['pool']['prior']['fresh']['span'][1] = .5
        with self.assertRaises(ValueError):
            review.validate(c)

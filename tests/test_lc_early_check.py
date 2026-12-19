"""Public identities and counterexamples. No commercial observations required."""
import copy
import itertools
import unittest

import numpy as np

from scripts.lc_evidence import early_check as ec


class EarlyAccounting(unittest.TestCase):
    def test_arithmetic_remainder_and_equal_levels(self):
        total = np.array([17.,17.,19.,14.,21.,20.])
        columns = np.array([[3.,9.],[2.,16.],[4.,12.],[5.,9.],[4.,14.],[7.,10.]])
        p = np.log([12.,14.,13.,19.,11.,16.])
        for j in (None,1):
            out, raw, u = ec.decompose(p,total,columns,j)
            self.assertAlmostEqual(raw[0,0],-1/17)
            self.assertAlmostEqual(raw[0,2],-6/17)
            identity = np.eye(5)
            projection = identity-np.ones_like(identity)/5
            if j is not None:
                direction = np.array([1.,-1.,0.,0.,0.])
                projection -= np.outer(direction,direction)/2.
            np.testing.assert_allclose(u,projection@raw,atol=1e-13)
            q = projection@np.diff(np.log(total))
            np.testing.assert_allclose(q,u.sum(axis=1),atol=1e-13)
            self.assertAlmostEqual(np.var(q,ddof=1),sum(out[k] for k in ec.PARTS))
            self.assertAlmostEqual(np.corrcoef(np.diff(p),q)[0,1],sum(out['same_add']))
            two,__,___ = ec.decompose(p,total*1e4,columns*1e4,j)
            for k in ec.PARTS:
                self.assertAlmostEqual(two[k],out[k])

    def test_bad_series_rejected(self):
        with self.assertRaises(ValueError):
            ec.decompose(np.arange(5.),np.ones(5),np.array([[2.,1.]]*4+[[3.,0.]]))

    def test_step_limits(self):
        p = np.log([10.,9.,13.,15.,12.,13.])
        q = np.log([14.,10.,13.,19.,21.,17.])
        for j in (None,1):
            step = 3
            r = ec.break_bound(p,q,step,j)
            shifts = np.linspace(-4.,4.,501)
            b = np.diff(q[:,None]+(np.arange(6)>=step)[:,None]*shifts,axis=0)
            b -= b.mean(axis=0)
            if j is not None:
                b[:2] = b[:2].mean(axis=0)
            a = np.diff(p)
            a -= a.mean()
            self.assertGreaterEqual(np.var(b,axis=0,ddof=1).min(),r['min_variance']-1e-13)
            self.assertAlmostEqual(r['variance']*(1-r['removable']),r['min_variance'])
            for k,s in [('same',a),('p_leads',np.r_[0.,a[:-1]])]:
                values = (s@b)/(np.linalg.norm(a)*np.linalg.norm(b,axis=0))
                self.assertLessEqual(values.max(),r[k]['high']+1e-13)
                self.assertGreaterEqual(values.min(),r[k]['low']-1e-13)
                self.assertAlmostEqual(values[250],r[k]['observed'])
        self.assertEqual(ec.extrema(-4.,3.),dict(low=-5.,high=3.))
        self.assertEqual(ec.extrema(4.,-3.),dict(low=-3.,high=5.))

    def test_sign_of_endpoints_need_not_survive_mixing(self):
        # Both series have a larger first log growth than second (9>8).
        # Their equally weighted LEVELS have the opposite ordering (9<20.25).
        p = np.array([0.,1.,0.])
        x = np.array([[1.,8.],[3.,3.],[8.,1.]])
        y = np.diff(np.log(x),axis=0)
        self.assertTrue(np.all(y[0]>y[1]))
        self.assertEqual(ec.sign_check(p,x,max_depth=0)[0]['status'],'unresolved')
        self.assertEqual(ec.sign_check(p,x)[0]['status'],'both')

    def test_weight_triangle(self):
        x = np.array([[1.,1.,1.],[2.,3.,4.],[1.,1.1,1.2],[3.,4.,5.]])
        p = np.array([0.,1.,0.,1.])
        for h in (None,1):
            a = ec.residual(ec.center(np.diff(p)),h)
            a /= np.linalg.norm(np.diff(p)-np.diff(p).mean())
            for v in ec.split(np.eye(3)):
                low,high,s = ec.bounds(a,x,v)
                for k in range(11):
                    for l in range(11-k):
                        weights = np.array([k,l,10-k-l])/10@v
                        q = a@np.diff(np.log(x@weights))
                        self.assertTrue(low-1e-12<=q<=high+1e-12)
                self.assertTrue(min(s)>=low and max(s)<=high)
            r,cells = ec.sign_check(p,x,h)
            self.assertEqual(r['status'],'positive')
            self.assertAlmostEqual(sum(4**(-c['depth']) for c in cells),1.)
            self.assertEqual(ec.sign_check(-p,x,h)[0]['status'],'negative')

    def test_antialiased_bar(self):
        # Check the dynamic program against all ordered segmentations.
        patches = np.array([[0.,0.],[.2,.1],[.4,.5],[.3,.8],[.1,.7],[.9,.1],[.8,.1]])
        palette = np.array([[0.,0.],[0.,1.],[1.,0.]])
        def error(v):
            starts = np.r_[0,v,len(patches)]
            return np.sum((patches-np.repeat(palette,np.diff(starts),axis=0))**2)
        found = ec.charts.best_stack(patches,palette)
        expected = min(error(x) for x in itertools.combinations(range(1,len(patches)),2))
        self.assertAlmostEqual(error(found),expected)

    def test_rounding_bounds(self):
        p = np.array([1.,1.1,1.5,.8])
        x = np.array([[12.,14.],[17.,13.],[18.,15.],[14.,11.]])
        half = np.array([.5,.3,.4,.5])
        w = np.array([.31,.69])
        for pulse in (None,1):
            corners = ec.box_ends(p,x,half,pulse)
            def numerator(y):
                q = ec.center(np.diff(np.log(y@w)))
                if pulse is not None:
                    q[:2] = q[:2].mean()
                return float(ec.center(np.diff(p))@q)
            scores = [numerator(x+np.reshape(s,x.shape)*half[:,None])
                      for s in itertools.product([-1,1],repeat=x.size)]
            self.assertAlmostEqual(min(scores),numerator(corners['minimum']))
            self.assertAlmostEqual(max(scores),numerator(corners['maximum']))

    def test_portable(self):
        record = ec.read(ec.OUT)
        z = ec.validate(record)
        self.assertEqual(record['charts']['annual']['mix_2022'],4)
        for profile in record['charts']['profiles']:
            self.assertEqual(profile['mica_spodumene'][0],17)
            self.assertEqual(profile['grades_book'][0],17)
            self.assertEqual(profile['same_page'][0],3)
        for v in z.values():
            for k in ('route','grade'):
                for scenario in ('mixture','minimum','maximum'):
                    self.assertEqual(v[k]['early'][scenario]['status'],'negative')
                    self.assertEqual(v[k]['late'][scenario]['status'],'positive')
            self.assertLess(v['step']['max_ratio'],1.)
            for k in ('same','p_leads'):
                self.assertLess(v['step'][k]['high'],v['route']['late'][k])
        copy_ = copy.deepcopy(record)
        copy_['results']['monthly']['route']['early']['cross'] += .001
        with self.assertRaises(ValueError):
            ec.validate(copy_)


if __name__ == '__main__':
    unittest.main()

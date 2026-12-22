"""Independent checks of inventory aggregation, the geometric bound and witnesses."""
import copy
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import stock_joint_mask as sm

geo = sm.geo


def fixture(seed=20261223129):
    rng = np.random.default_rng(seed)
    panels = []
    for n in [6,3]:
        slopes = np.array([.011,.013,.09,.025])[:,None,None]
        base = np.array([.5,.2,.008,.02])[:,None,None]
        levels = base*np.exp(slopes*rng.normal(size=(4,n,69)))
        for end in [64,68]:
            panels.append(tuple(levels[:,:,52:end]))
    return panels


def independent(panels,weight,bottom,linear=False):
    """Average path covariance matrices, then normalize."""
    result = []
    for p,q,free,locked in panels:
        obs = free+weight*locked+bottom
        s = np.diff(obs if linear else np.log(obs))
        c = np.mean([np.cov([np.diff(np.log(x)),np.diff(np.log(y)),z])
                     for x,y,z in zip(p,q,s,strict=True)],axis=0)
        result.extend(c[2,:2]/np.sqrt(c[2,2]*np.diag(c)[:2]))
    return np.array(result)


class StockMasks(unittest.TestCase):
    def test_calendar_and_targets(self):
        self.assertEqual(sm.PLAN['dates'],{'short':[53,64],'extended':[53,68]})
        self.assertEqual(sum(map(len,sm.PLAN['cases'].values())),66)
        market = sm.pc.truth()
        obj = sm.objective(market)
        for row,name in zip(obj.target,sm.SOURCES):
            for i,(b,w,k) in enumerate(sm.COORD):
                self.assertEqual(row[i],market[w][name][k])
                if k=='qs_route':
                    self.assertNotAlmostEqual(row[i],market[w][name]['qs'],places=6)
        for name,mask in sm.SUBSETS.items():
            b,w = name.split('_')
            self.assertEqual(sum(mask),(2 if b=='both' else 1)*(2 if w=='both' else 1)*2)
        cand = np.linspace(-.6,.8,8)
        true_worst = abs(cand-obj.target[:2]).max(0)
        np.testing.assert_allclose(abs(cand-obj.target[2])+obj.pad[2],true_worst,atol=1.e-14)
        self.assertAlmostEqual(obj.evaluate(cand)[obj.njoint-1],max(true_worst))

    def test_actual_models_locked_classes(self):
        for group,keys in sm.PLAN['cases'].items():
            m = sm.pc.instance(group,keys[0])
            x = np.tile(m.center,(4,1))
            x[:,5] *= np.array([1.01,1.03,.98,1.])
            y = np.tile(m.positive_anchor,(4,1))
            y[:,2] *= np.array([1.,.99,1.01,1.02])
            z = m.recover(x,y,np.zeros((4,3)))
            held = ((1-m.late)*y[:,2]+m.late*x[:,5])*m.e/m.loss
            self.assertGreater(np.ptp(held),0.)
            np.testing.assert_allclose(z['client'],m.tau*held,rtol=0.,atol=1.e-14)
            np.testing.assert_allclose(z['earmarked'],(1-m.tau)*held,rtol=0.,atol=1.e-14)
            own,customer = .27,.72
            agg = (1-m.tau)*own+m.tau*customer
            np.testing.assert_allclose(own*z['earmarked']+customer*z['client'],agg*held,atol=1.e-14)

    def test_reparameterization_and_edges(self):
        panels = fixture()
        model = geo.Geometry(panels)
        for weight in [0.,.11,.5,.86,1.]:
            for bottom in [0.,.0002,.01,.5]:
                r,a = model.scaled(weight,bottom)
                np.testing.assert_allclose(model.physical(r,a),[weight,bottom],atol=1.e-14)
                expect = independent(panels,weight,bottom)
                np.testing.assert_allclose(model.point(r,a),expect,rtol=0.,atol=2.e-12)
                np.testing.assert_allclose(model.direct(weight,bottom),expect,rtol=0.,atol=2.e-12)
            endpoint = independent(panels,weight,0.,True)
            np.testing.assert_allclose(model.point(r,0.),endpoint,rtol=0.,atol=2.e-12)
        with self.assertRaises(ValueError):
            model.physical(.5,0.)
        with self.assertRaises(ValueError):
            model.scaled(.5,-.01)
        with self.assertRaises(ValueError):
            geo.Geometry([(*panels[0][:2],np.zeros_like(panels[0][2]),panels[0][3])])
        with self.assertRaises(ValueError):
            p,q,i,l = panels[0]
            bad = geo.Geometry([(p,q,np.ones_like(i),np.ones_like(l))])
            bad.point(.5,.5)

    def test_box_and_gradient(self):
        model = geo.Geometry(fixture(125))
        obj = sm.objective(sm.pc.truth())
        rng = np.random.default_rng(631)
        # Small-a derivative against an independent quadrature of
        # -Delta w * integral w/(1+a*w)^2 along the date pair.
        w = np.array([[-.87,.03,.91,.91]])
        w0,w1 = geo.endpoints(w)
        h,z = np.polynomial.legendre.leggauss(24)
        s = w0+(w1-w0)*(h[:,None]+1.)/2
        for a in [0.,1.e-8,.0009,.001,.5,1.]:
            true = -.5*(w1-w0)*(z@(s/(1.+a*s)**2))
            np.testing.assert_allclose(geo.slope(w0,w1,a,geo.motion(w,a)),true,atol=3.e-12,rtol=0.)
        for j in range(32):
            radius = rng.uniform(.001,.035,size=2)
            mid = rng.uniform(radius,1.-radius)
            c,G,e,_,floor = model.enclosure(mid,radius)
            self.assertGreater(floor,0.)
            bound = obj.lower(c,G,e,radius)
            for axis in np.eye(2):
                bump = axis*1.e-5
                fd = (model.point(*(mid+bump))-model.point(*(mid-bump)))/2.e-5
                np.testing.assert_allclose(G@axis,fd,atol=5.e-9,rtol=0.)
            for h in np.vstack([rng.uniform(-1.,1.,(6,2)),[[1.,-1.],[-1.,1.],[1.,1.],[-1.,-1.]]]):
                dev = h*radius
                point = model.point(*(mid+dev))
                self.assertTrue((abs(point-c-G@dev)<=e).all())
                self.assertTrue((obj.evaluate(point)>=bound-1.e-13).all())

    def test_joint_constraint_not_independent_intervals(self):
        # p and q identical. Either target can be reached separately, but
        # demanding both +.2 and -.2 from the same reporting rule costs .2.
        rng = np.random.default_rng(33)
        x,y = rng.normal(size=(2,6,16))
        p = np.exp(.02*x)
        model = geo.Geometry([(p,p,1.+.015*x,2.-.03*x+.02*y)])
        obj = geo.Objectives([[.2,-.2]],[[True,True]])
        rec = geo.solve(model,obj,offset=False)
        lo,hi = rec['lower'][0],rec['upper'][0]
        self.assertLessEqual(lo,.2+geo.GUARD)
        self.assertGreaterEqual(hi,.2-geo.GUARD)
        self.assertLessEqual(hi-lo,geo.PRECISION)
        self.assertTrue((sm.ranges(rec,2)[:,1]<-.2).all())
        self.assertTrue((sm.ranges(rec,2)[:,2]>.2).all())
        self.assertLessEqual(abs(model.direct(*rec['witness'][0])[0]),geo.PRECISION)

    def test_finite_witness_and_unit_change(self):
        panels = fixture(779)[:1]
        true = independent(panels,.31,.003)
        obj = geo.Objectives([true],[[True,True]])
        for unit in [1.,213.]:
            scaled = [(p,q,unit*i,unit*l) for p,q,i,l in panels]
            model = geo.Geometry(scaled)
            fit = geo.solve(model,obj)
            self.assertLess(fit['upper'][0],geo.PRECISION)
            self.assertLessEqual(fit['lower'][0],geo.GUARD)
            for j,(lam,base) in enumerate(fit['witness']):
                self.assertLessEqual(0.,lam)
                self.assertLessEqual(lam,1.)
                self.assertTrue(0.<=base<np.inf)
                val = geo.Objectives.evaluate(obj,model.direct(lam,base))
                self.assertAlmostEqual(val[j],fit['upper'][j],places=12)
            for lam in np.linspace(0.,1.,9):
                for bottom in [0.,.0001,.001,.02,1.,1.e6]:
                    direct = obj.evaluate(model.direct(lam,unit*bottom))
                    self.assertTrue((direct>=fit['lower']-geo.GUARD).all())

    def test_no_survivor_selection(self):
        failed = dict(accepted=False,policy='x',archive='y')
        sm.check_result(failed,failed,None)
        with self.assertRaises(ValueError):
            sm.check_result(dict(failed,regimes={}),failed,None)
        with self.assertRaises(ValueError):
            sm.check_trace([],'m',{'incomplete':dict(accepted=True)},sm.objective(sm.pc.truth()))
        with self.assertRaisesRegex(ValueError,'Missing ownership groups'):
            sm.collect(sm.VERIFY/'missing-stock-group-fixture',None,None)
        with patch.object(sm,'check_hashes'):
            with self.assertRaises(ValueError):
                sm.validate(dict(plan=sm.PLAN,groups={'m':{}},market=sm.pc.truth()))

    @unittest.skipUnless(sm.OUT.exists(),'The complete 66-rule publication is a separate check')
    def test_published_inventory_comparisons(self):
        record = sm.validate(sm.read(sm.OUT))
        obj = sm.objective(sm.pc.truth())
        for group,g in record['groups'].items():
            for key,case in g['cases'].items():
                table = list(sm.comparisons(group,key,case,obj))
                self.assertEqual(len(table),72 if case['accepted'] else 0)
        altered = copy.deepcopy(record)
        altered['groups']['p']['cases'].pop(next(iter(altered['groups']['p']['cases'])))
        with self.assertRaises(ValueError):
            sm.validate(altered)


if __name__=='__main__':
    unittest.main()

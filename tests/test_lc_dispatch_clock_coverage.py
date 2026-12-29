import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import dispatch_clock_coverage as c


class ClockBounds(unittest.TestCase):
    def test_frozen_signatures(self):
        z = c.read(c.PUBLIC)
        c.verify(z)
        z['cases']['two/full/free/0.5/strict/all']['segments'] += 1
        with self.assertRaises(ValueError):
            c.verify(z)

    def test_closed_sweep_isolated_points_and_gap(self):
        raw = [[[0.,.2],[.05,.1],[.25,.4],[.8,1.]],[[.2,.3],[.4,.8]]]
        answer = [[.2,.2],[.25,.3],[.4,.4],[.8,.8]]
        self.assertEqual(c.intersect([c.union(a) for a in raw]),answer)
        self.assertEqual(c.sweep(raw),answer)
        self.assertEqual(c.sweep(raw+[[]]),[])
        self.assertIsNone(c.sweep([]))
        self.assertEqual(len(c.union([[0.,.25],[np.nextafter(.25,1.),1.]])),2)

    def test_no_common_share_despite_nonempty_members(self):
        r = c.aggregate([[[.1,.2],[.75,.95]],[[.21,.74]]])
        self.assertEqual((r['n'],r['empty'],r['split'],r['segments'],r['common']),(2,0,1,0,[]))
        c.check(r)

    def test_single_edition_needed(self):
        dates = ['a','b','c']
        history = {k:dict(prints=[dict(sha256=k)],downstream_t=40) for k in dates}
        tables = {'20250426':dict(a=1,b=2),'20250920':dict(b=3,c=4)}
        obs = c.coverage(history,tables,dates,True)
        self.assertNotIn(('five','full'),obs)
        self.assertNotIn(('two','second'),obs)
        self.assertEqual(obs['five','second'],('20250920',[3,4]))

    def test_direct_tonnes_with_initial_variable(self):
        # U1 and U2 in tonnes, test a fixed share independently using lambda,J0.
        rng = np.random.default_rng(930)
        for _ in range(6):
            z = rng.uniform(.1,1.1,6)
            l,r,f,g,prior,steady = z
            u,v = rng.uniform(70.,160.,2)
            s = rng.uniform(20.,120.,3)
            for mode,old in [('free',None),('zero',0.),('steady',steady),('parent',prior)]:
                a,b = c.checked(z[None],[u,v],s,'full',mode,.5)[0]
                points = [.0,.23,.73,1.]
                if np.isfinite(a):
                    points.extend([a,b,(a+b)/2.])
                for h in points:
                    first,second = l+(1-h)*f,r+(1-h)*g+.99*h*f
                    mat = [[first,.99],[-first,-.99],[second,0.],[-second,0.],[h*f,0.],[h*g,0.]]
                    rhs = [u+.5,.5-u,v+.5,.5-v,s[1]+.5,s[2]+.5]
                    eq = {} if old is None else dict(A_eq=[[-old*h,1.]],b_eq=[0.])
                    lp = linprog([0.,0.],A_ub=mat,b_ub=rhs,bounds=[(0.,None),(0.,s[0]+.5)],**eq)
                    self.assertIn(lp.status,[0,2])
                    self.assertEqual(a<=h<=b,lp.success)

    def test_unobserved_entry_can_be_zero_or_positive(self):
        p = np.array([[.3,.4,.7,.6,.55,.9]])
        u = [90.,100.]
        x = c.checked(p,u,[50,90,90],'full','free',.5)
        self.assertLessEqual(x[0,0],.5)
        self.assertGreaterEqual(x[0,1],.5)
        self.assertGreater(c.entry_floor(p,u,[50,90,90],.5)['minimum'],0.)
        for m in c.MODES[1:]:
            a = c.checked(p,u,[50,90,90],'full',m,.5)
            self.assertFalse(a[0,0]<=.5<=a[0,1])

    def test_unavailable_initial_stock_and_wrong_calendar(self):
        p = np.ones((1,6))
        for s in ([1.,2.],[1.,2.,0.]):
            with self.assertRaises(ValueError):
                c.checked(p,[100.,100.],s,'full','parent',.5)
        with self.assertRaises(ValueError):
            c.checked(p,[100.,100.],[50.,50.],'second','steady',.5)


if __name__=='__main__':
    unittest.main()

"""Synthetic tests only for #524."""
from dataclasses import asdict
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import delivery_prior_monotone as m


class PriorMapTests(unittest.TestCase):
    def test_hidden_gap_in_hull_and_switching(self):
        x = dict(a=[(2,2)],b=[(1,1),(5,5)],c=[(4,4)])
        y = dict(a=(2,2),b=(3,3),c=(4,4))
        z = m.evaluate(x,y)
        self.assertFalse(z['monotone'] or z['scale'])
        self.assertTrue(z['hull_monotone'] and z['hull_scale'])
        x['b'].append((3,3))
        self.assertEqual(m.evaluate(x,y)['scale_set'],[[1.,1.]])
        x['b'] = [(2,4)]
        self.assertTrue(m.evaluate(x,y)['monotone'])

    def test_disconnected_scale_and_unbounded_upper(self):
        x = dict(a=[(1,1),(3,3)],b=[(0,4)])
        y = dict(a=(3,3),b=(1,2))
        self.assertEqual(m.evaluate(x,y)['scale_set'],[[1.,1.],[3.,3.]])
        self.assertEqual(m.evaluate(dict(a=[(0,2)]),dict(a=(1,1)))['scale_set'],[[.5,None]])

    def test_ties_and_distinct_order(self):
        y = dict(a=(3,4),b=(2,2))
        equal = dict(a=[(2,2)],b=[(2,2)])
        result = m.diagnose(equal,y)
        self.assertEqual(result['native']['pairs'],1)
        self.assertEqual(result['native']['strict_pairs'],0)
        self.assertEqual(result['tests']['monotone'],'uncertain')
        equal['b'] = [(3,4)]
        self.assertEqual(m.diagnose(equal,y)['tests']['monotone'],'separated')
        y['b'] = (2,3)
        self.assertTrue(m.evaluate(equal,y)['monotone'])
        y['b'] = (5,5)
        equal['b'] = [(9,10)]
        z = m.evaluate(equal,y)
        self.assertTrue(z['monotone'])
        self.assertFalse(z['scale'])

    def test_exhaustive_three_month_finite_support(self):
        supports = [[(v,v) for v in (1,2,3) if k & (1<<(v-1))] for k in range(1,8)]
        y = {0:(1,1),1:(3,4),2:(2,3)}
        for choices in product(supports,repeat=3):
            x = dict(enumerate(choices))
            feasible = any(all(y[i][1]>=y[j][0] or points[i]<points[j]
                               for i,j in product(range(3),repeat=2)) for points in product(*choices))
            self.assertEqual(m.evaluate(x,y)['monotone'],feasible)

    def test_custody_and_production(self):
        p = SimpleNamespace(inventory_survival=.8)
        core = SimpleNamespace(p=p,e=.25,c0=SimpleNamespace(q=2.,commitment=.5),
                               usable=1.,A=1.,tau=.5,ded=.4)
        t = SimpleNamespace(m=core,center=np.zeros(27))
        t.center[4] = 2.
        v = m.technology(t,.5)
        self.assertEqual(v,(2.,.25,.8))
        r = m.custody(*v,.75,.8)
        self.assertEqual(r,dict(full=[.5,.5],flexible=[.375,.5]))
        t.center[4] = 1.
        with self.assertRaises(ValueError):
            m.technology(t,.5)

    def test_stock_rounding_conditional_on_current_anchor(self):
        def point(v,h=0.):
            return m.survey.Measure(v,h,'2026-01-01','test','2026-01-02')
        stock,output,older = point(50.),point(100.,4.),point(20.)
        row = dict(anchor=dict(stock=asdict(stock),output=asdict(output),cover=.5),
                   observed=dict(previous_stock=asdict(older)),previous_month='2025-12',
                   **m.survey.ratio_boxes(stock,output,(older,None,None),.5))
        bounds = m.boxes('2026-01',row)
        self.assertEqual(bounds[m.survey.VARIANTS[-1]],[19.5/101.,20.5/99.])
        row['anchor']['cover'] = .51
        with self.assertRaises(ValueError):
            m.boxes('2026-01',row)

    def test_no_coverage_is_not_positive_evidence(self):
        self.assertEqual(m.diagnose({'a':[]},{'a':(2,2)})['status'],'missing')
        subset = m.diagnose({'a':[(2,3)],'b':[(1,2)]},{'a':(1,2),'b':None})
        self.assertEqual((subset['status'],subset['missing']),('subset',['b']))


if __name__=='__main__':
    unittest.main()

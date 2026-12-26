"""#534 synthetic calendars and one-root d5 measurements."""
from dataclasses import asdict
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import delivery_history_measure as hm


def row(cover=.4,stock=32.,output=80.,plan=80.):
    def value(x):
        return None if x is None else hm.survey.Measure(x,0.,'2026-01-01','test','2026-01-02')
    end,y = value(100*cover),value(100.)
    prev = list(map(value,(stock,output,plan)))
    fields = dict(zip(hm.COORDS,prev,strict=True))
    return dict(month='2026-01',previous_month='2025-12',cover=cover,
                anchor=dict(stock=asdict(end),output=asdict(y),cover=cover),
                observed={k:asdict(s) for k,s in fields.items() if s is not None},
                missing={k:'absent' for k,s in fields.items() if s is None},
                **hm.survey.ratio_boxes(end,y,prev,cover))


def tree():
    center = np.zeros(27)
    center[[4,17,18,19]] = [1.,1.,.1,.4]
    m = SimpleNamespace(c0=SimpleNamespace(q=1.),p=SimpleNamespace(inventory_survival=1.),
                        positive_anchor=np.ones(24),e=.25,tau=.5)
    def allocation(x,v):
        z = dict(q=1.25,physical=.5,inv=.4,due=.4,due_next=.4,physical_delivery=1.15,
                 ds=.75,earmarked=.05,client=.05,planned=1.4)
        return {k:np.array([a]) for k,a in z.items()}
    t = SimpleNamespace(center=center,m=m,allocation=allocation)
    x,v = [[np.broadcast_to(0.,(8**j,w)) for j in range(6)] for w in (27,32)]
    x[0] = center[None].copy()
    x[0][0,18] = .3
    x[1] = np.zeros((8,27))
    x[1][:,[4,17,18,19]] = [1.25,1.4,.4,.4]
    v[0] = np.zeros((1,32))
    v[0][0,0] = np.log(1.25)
    return t,x,v


class MeasurementTests(unittest.TestCase):
    def test_endogenous_denominator_and_inherited_date(self):
        z = hm.assess(*tree(),row())
        self.assertEqual(z['denominator'],1.25)
        self.assertEqual(z['model']['plan'],.8)
        self.assertAlmostEqual(z['model']['previous_stock'],.32)
        for h in z['variants'].values():
            self.assertTrue(all(v['with_current_status']=='compatible' for v in h.values()))
        self.assertEqual(z['current_output_status'],'compatible')

    def test_level_does_not_fit_current_production_by_construction(self):
        obs = row(.5,40.,100.,100.)
        z = hm.assess(*tree(),obs,'level')
        self.assertEqual(z['denominator'],1.)
        self.assertEqual(z['q_deviation'],.25)
        self.assertAlmostEqual(z['actual_cover_error'],-.1)
        h = z['variants']['point']['full']
        self.assertEqual(h['joint_status'],'compatible')
        self.assertEqual(h['with_current_status'],'contradicted')
        with self.assertRaises(ValueError):
            hm.assess(*tree(),obs)

    def test_custody_ranges_keep_current_anchor(self):
        for stock,accepted in [(30.,('client','flexible')),(25.,('flexible',)),(21.,())]:
            z = hm.assess(*tree(),row(stock=stock))
            h = z['variants']['point']
            self.assertEqual(tuple(k for k,v in h.items() if v['joint_status']=='compatible'),accepted)
        z = hm.assess(*tree(),row(stock=32.3))
        self.assertEqual(z['variants']['point']['full']['stock_status'],'contradicted')
        self.assertEqual(z['variants'][hm.VARIANTS[-1]]['full']['stock_status'],'compatible')

    def test_joint_denominator_can_exclude_successful_marginals(self):
        nums = dict(previous_stock=[1.,1.],previous_output=[2.,2.],plan=[1.,1.])
        s = hm.compare((1.,2.),nums,(1.,1.),1.,1.,1.)
        for key in ('stock_status','output_status','plan_status'):
            self.assertEqual(s[key],'compatible')
        self.assertEqual(s['quantity_status'],'contradicted')
        self.assertEqual(s['joint_status'],'contradicted')
        near = hm.compare((1.,1.),nums,(1.+hm.EPS/2.,1.+hm.EPS/2.),2.,1.,1.)
        self.assertEqual(near['joint_status'],'ambiguous')

    def test_missing_report_does_not_remove_stock_information(self):
        s = hm.assess(*tree(),row(output=None,plan=None))['variants']['point']['full']
        self.assertEqual(s['stock_status'],'compatible')
        self.assertEqual(s['quantity_status'],'missing')
        self.assertIsNone(s['plan_gap'])
        self.assertEqual(s['joint_status'],'missing')

    def test_forged_calendar_and_incomplete_carry(self):
        obs = row()
        obs['previous_month'] = '2025-11'
        with self.assertRaises(ValueError):
            hm.assess(*tree(),obs)
        t,x,v = tree()
        with self.assertRaises(ValueError):
            hm.assess(t,x[:-1],v[:-1],row())
        x[1][7,18] += .01
        with self.assertRaises(ValueError):
            hm.assess(t,x,v,row())


if __name__=='__main__':
    unittest.main()

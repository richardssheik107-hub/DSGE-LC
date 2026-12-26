"""Synthetic-only tests of #513. Nothing here loads survey or tree archives."""
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import delivery_prior_quantity as q
from tests.test_lc_delivery_prior_resource import artificial


def fixture():
    t,x,u = artificial()
    result = q.resource.independent(t,x,u)
    v = result['branches']['negative']
    Q = x[0,4]
    stock = (v['prior_stock']+t.m.e*v['due']/t.m.p.inventory_survival)/Q
    plan = 1.-v['forcing']/(t.m.k*Q)
    cover = (x[0,18]+t.m.e*x[0,19]/t.m.p.inventory_survival)/Q
    args = dict(month='2026-01',previous_month='2025-12',dimensions=q.DIMENSIONS,
                anchored_vertices=[[stock,1.,plan]],opening_ratio=cover)
    return (t,x,u,result),args


class PriorQuantityTests(unittest.TestCase):
    def test_prepaid_lots_and_current_denominator(self):
        # H_old=20, Q_old=80, H=25, Q=100, model unit=.002. Prior physical=.04.
        got = q.physical(.2,.02,.0792,.25,.99,(.2,.2))
        self.assertAlmostEqual(got['model_stock_ratio'],.2)
        self.assertEqual(got['stock_only_status'],'compatible')
        for incorrect in (.25,.1,.15):
            self.assertEqual(q.match(got['model_stock_ratio'],(incorrect,incorrect))[0],'contradicted')
        self.assertEqual(q.match(.2+q.EPS/2.,(.2,.2))[0],'ambiguous')
        self.assertEqual(q.match(.2+q.STATE/2.,(.2,.2))[0],'compatible')

    def test_three_nested_stages_and_stale_source(self):
        inputs,kwargs = fixture()
        stock,output,plan = kwargs['anchored_vertices'][0]
        result = q.independent(*inputs,**kwargs)
        self.assertEqual(set(result['branches']),set(q.OPEN+q.HISTORY))
        for stage in q.STAGES:
            self.assertEqual(result[stage+'status'],'compatible')
            self.assertEqual(result['history_'+stage+'status'],'compatible')
        kwargs['anchored_vertices']=[[stock,output,plan+.01]]
        bad=q.independent(*inputs,**kwargs)
        self.assertEqual(bad['quantity_status'],'compatible')
        self.assertEqual(bad['plan_status'],'contradicted')
        self.assertEqual(bad['branches']['negative']['plan_reason'],'empty_joint_section')
        kwargs['anchored_vertices']=[[stock,10.,plan]]
        self.assertEqual(q.independent(*inputs,**kwargs)['quantity_status'],'contradicted')
        inputs[-1]['branches']['negative']['prior_stock']+=.001
        with self.assertRaises(ValueError):
            q.independent(*inputs,**kwargs)

    def test_no_mixing_news_signs(self):
        inputs,kwargs = fixture()
        t,x,_,src=inputs
        point=kwargs['anchored_vertices'][0]
        point[2]=1.-src['branches']['positive']['forcing']/(t.m.k*x[0,4])
        test=q.independent(*inputs,**kwargs)
        self.assertEqual(test['branches']['negative']['status'],'compatible')
        self.assertEqual(test['branches']['positive']['status'],'contradicted')
        self.assertEqual(test['plan_status'],'contradicted')

    def test_shared_denominator_blocks_a_rectangle_false_match(self):
        inputs,kwargs = fixture()
        stock,_,plan=kwargs['anchored_vertices'][0]
        # Only the common denominator varies. Stock fixes its reciprocal to
        # one. The plan is then inconsistent even though all boxes overlap.
        kwargs['anchored_vertices']=[[d*stock,d,d*(plan+.01)] for d in (.9,1.1)]
        result=q.independent(*inputs,**kwargs)
        self.assertEqual(result['quantity_status'],'compatible')
        self.assertEqual(result['plan_status'],'contradicted')
        self.assertEqual(result['relaxed']['plan_status'],'compatible')

    def test_exact_cut_and_near_boundary(self):
        # y_stock=1 fixes y_output=1.5, while the plan remains free on this face.
        cloud=q.support([[.5,1.,.75],[.5,1.,1.25],[1.5,2.,.75],[1.5,2.,1.25]],q.DIMENSIONS)
        self.assertEqual(q.section(cloud,1.,1.,0.,.25,1.,True),(1.5,1.5))
        self.assertIsNone(q.section(cloud,.5-q.EPS/2.,1.,0.,.25,1.,True))
        self.assertIsNotNone(q.section(cloud,.5-q.EPS/2.,1.,0.,.25,1.,True,q.EPS))
        with self.assertRaises(ValueError):
            q.support([[1.,1.]],('previous_output','previous_stock'))

    def test_anchor_required_and_calendar_gaps_are_not_bridged(self):
        from scripts.lc_evidence import delivery_previous_survey as survey
        inputs,kwargs=fixture()
        center=kwargs['opening_ratio']
        variant=survey.VARIANTS[1]
        stock=SimpleNamespace(value=center*128.,half=0.)
        output=SimpleNamespace(value=128.,half=.1)
        old=[SimpleNamespace(value=x*128.,half=0.) for x in kwargs['anchored_vertices'][0]]
        geometry=survey.ratio_boxes(stock,output,old,center)
        row=dict(anchor=dict(cover=center,stock=vars(stock),output=vars(output)),
                 previous_month=kwargs['previous_month'],**geometry,
                 observed={k:vars(z) for k,z in zip(q.DIMENSIONS,old)})
        result=q.evaluate_row(*inputs,kwargs['month'],row,variant)
        self.assertEqual(result['plan_status'],'compatible')
        fixed=row['anchored_vertices'][variant]
        row['anchored_vertices'][variant]=row['vertices'][variant]
        test=q.evaluate_row(*inputs,kwargs['month'],row,variant)
        self.assertFalse(test['anchor_verified'])
        self.assertEqual(test['status'],'ambiguous')
        row['anchored_vertices'][variant]=fixed
        row['anchor']['cover']+=.01
        test=q.evaluate_row(*inputs,kwargs['month'],row,variant)
        self.assertFalse(test['anchor_verified'])
        self.assertEqual(test['status'],'ambiguous')
        self.assertEqual(test['relaxed']['status'],'compatible')
        kwargs['previous_month']='2025-11'
        self.assertEqual(q.independent(*inputs,**kwargs)['status'],'missing')

    def test_partial_observations_and_unsupported_parent(self):
        inputs,kwargs=fixture()
        kwargs['dimensions']=q.DIMENSIONS[:1]
        kwargs['anchored_vertices']=[kwargs['anchored_vertices'][0][:1]]
        outcome=q.independent(*inputs,**kwargs)
        self.assertEqual(outcome['status'],'compatible')
        self.assertEqual(outcome['quantity_status'],'missing')
        self.assertEqual(outcome['plan_status'],'missing')
        t,x,u,_=inputs
        x[:,18]=0.
        self.assertEqual(q.independent(t,x,u,**kwargs)['status'],'ineligible')
        with self.assertRaises(ValueError):
            q.independent(t,x[:-1],u[:-1],**kwargs)
        with self.assertRaises(ValueError):
            q.interval((2.,1.))

    def test_prior_dedicated_bottleneck_only_for_continuous_history(self):
        shares=np.array([.42571723,.33631414,.23796863])
        ded=.19901854
        m=SimpleNamespace(usable=.875,ded=ded,shares=shares,other=shares-ded*np.array([.6,.2,.2]),
                          e=.25,tau=.5,k=2.5,p=SimpleNamespace(inventory_survival=.99,adjustment_q=.15))
        cells=np.array([.01]),np.array([.1]),np.array([[.2,.3,.3]])
        own,toll,total=q.earlier_limits(m,cells[2])
        self.assertGreater(total[0],.222)
        self.assertLess(own[0]+toll[0],.222)
        v=dict(forcing=0.,due=.0792,available=.05)
        args=m,.222,v,cells,(1.,1.),None
        self.assertEqual(q.quantity(*args,False)['status'],'compatible')
        self.assertEqual(q.quantity(*args,True)['status'],'contradicted')
        v['due']=.4
        self.assertEqual(q.quantity(*args,True)['reason'],'earlier_toll')

    def test_capacity_and_spending_require_same_ramp_interval(self):
        t,_,_ = artificial()
        # First cell has sufficient budget but too few slots. Second has
        # enough slots but is too costly. Neither cell works on its own.
        cells=np.array([.01,.3]),np.array([.1,.5]),np.array([[.4]*3,[1.]*3])
        v=dict(forcing=0.,due=.08,available=.05)
        result=q.quantity(t.m,.7,v,cells,(1.,1.),None,True)
        self.assertEqual((result['status'],result['reason']),('contradicted','no_common_ramp'))


if __name__=='__main__':
    unittest.main()

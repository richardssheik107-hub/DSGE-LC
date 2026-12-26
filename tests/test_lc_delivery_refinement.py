"""Portable controls and full private replay for the #485 open cells."""
import argparse
from pathlib import Path
import unittest
from tests.lc_live_highs import setUpModule  # Isolate SciPy's process-wide HiGHS scheduler.

import numpy as np

from scripts.lc_evidence import delivery_refinement as r, delivery_refinement_check as check
from tests.test_lc_delivery_movement import problem


class Refine(unittest.TestCase):
    def test_independent_rows(self):
        p,_,c=problem(40.,True)
        lo,duals=r.rate_support(p)
        independent=check.support(p,duals)
        np.testing.assert_allclose(lo,independent,atol=1.e-10)
        q=r.initial(p,c,lo)
        np.testing.assert_allclose(q,check.box0(p,c,lo))
        q[0,1:5]=[.12,.05,.05,.32]
        q[1,1:5]=[.33,.74,.73,.62]
        q[0,12:]=[.2,.1,.1,.1]
        q[1,12:]=[.7,.4,.5,.5]
        for a,b in zip(r.build(p,c,q),check.unstack(p,c,q),strict=True):
            np.testing.assert_allclose(a,b,atol=1.e-12)

    def test_history_must_stay_feasible(self):
        p,_,_=problem(20.)
        bounds,duals=r.rate_support(p)
        self.assertLess(bounds[1,0],1.e-8)
        duals[0][0]=1.
        with self.assertRaises(ValueError):
            check.support(p,duals)

    def exercise(self,limit,ceiling):
        p,known,c=problem(40.)
        control=r.replace(c,upper=np.array([1.,ceiling,ceiling,ceiling]),limit=limit)
        limits,duals=r.rate_support(p)
        outcomes={}
        for mode in r.TYPES:
            active=r.regime(control,mode)
            state,evidence,_=r.solve(p,active,limits,known,cap=20)
            check.confirm(p,active,check.support(p,duals),state,evidence)
            if state=='excluded' and evidence['kind']=='negative':
                evidence['margin']+=.01
                with self.assertRaises(ValueError):
                    check.confirm(p,active,limits,state,evidence)
            outcomes[mode]=state
        return r.classify(outcomes)

    def test_range_and_speed_are_separate(self):
        self.assertEqual(self.exercise(.7,.1),'box_only')
        self.assertEqual(self.exercise(.2,1.),'speed_only')
        self.assertEqual(self.exercise(.2,.1),'either_fails')
        self.assertEqual(self.exercise(.7,1.),'admitted')

    def test_witness_requires_common_rate(self):
        p,proof,c=problem(20.)
        box,_=r.rate_support(p)
        proof['rates'][8]=1.
        with self.assertRaises(ValueError):
            check.confirm(p,c,box,'possible',proof)

    def test_open_not_accepted(self):
        self.assertEqual(r.classify(dict(both='open',box='possible',speed='open')),'open')
        with self.assertRaises(ValueError):
            r.classify(dict(both='possible',box='possible',speed='excluded'))

    def test_public(self):
        answer=r.validate(r.read(r.OUT))
        self.assertEqual(answer['proofs'],162)
        self.assertEqual(sum(x['reasons'][1] for x in answer['cases']),48)
        self.assertEqual(sum(x['reasons'][3] for x in answer['cases']),6)
        answer['cases'][0]['outcomes'][1]-=1
        with self.assertRaises(ValueError):
            r.validate(answer)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('study','parent_a','parent_b','source_a','source_b','a','b'):
        cli.add_argument('--'+k,type=Path,required=True)
    a=cli.parse_args()
    print(r.audit(a.study,(a.parent_a,a.parent_b),(a.source_a,a.source_b),(a.a,a.b)))

"""#736. No recalibration, private files or tree solve needed."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_local_resolve as resolve


def metric(limit):
    return dict(raw=[0.]*4+[limit], score=[limit/2]*5, limit=limit, merit=limit)


class NonlinearChecks(TestCase):
    def test_complete_distinct_roster_and_no_smoke_inclusion(self):
        root = Path('resolve736')
        cases = [resolve.address(root,n,s*h) for n in resolve.NAMES
                 for h in resolve.STEPS for s in resolve.SIGNS]
        self.assertEqual(len(set(cases)), 32)
        self.assertNotIn(resolve.address(Path('smoke736'),resolve.NAMES[0],.001), cases)
        for n,h in (('k',.01),('k',0.),('other',.001)):
            with self.assertRaises(ValueError):
                resolve.address(root,n,h)

    def test_original_start_and_terminal_layer_and_budget(self):
        rows = [dict(alpha=0.,**metric(.1)),dict(alpha=.5,**metric(.01))]
        resolve.trace(rows,metric(.1),metric(.01))
        for last in (dict(rows[1],alpha=.3),dict(rows[1],raw=[.01]*4),
                     dict(rows[1],limit=.005),dict(rows[1],score=[np.nan]*5),
                     dict(rows[1],merit=.1)):
            with self.assertRaises(ValueError):
                resolve.trace([rows[0],last],metric(.1),{k:last[k] for k in metric(1.)})
        with self.assertRaises(ValueError):
            resolve.trace(rows,metric(.2),metric(.01))
        long = [dict(alpha=float(i>0),**metric(1./(1+i))) for i in range(20)]
        resolve.trace(long[:-1],metric(1.),metric(1./19))
        with self.assertRaises(ValueError):
            resolve.trace(long,metric(1.),metric(1./20))

    def test_different_dynamic_and_terminal_face_addresses(self):
        baseline = dict(H_I=np.array([-1,1,1]),leaf_stock=np.array([0,1]))
        new = dict(H_I=np.array([1,1,0]),leaf_stock=np.array([1,1]))
        self.assertEqual(resolve.switches(baseline,new),dict(H_I=2,leaf_stock=1))
        with self.assertRaises(ValueError):
            resolve.switches(baseline,dict(new,H_I=np.zeros(1)))

    def test_numerical_quotient_distinct_from_signed_gate(self):
        y = np.arange(40,dtype=float).reshape(8,5)/10.
        h = .0005
        item = dict(parameter='k',h=h,total=(y.mean(0)+.1).tolist(),up={},down={})
        def case(step):
            return dict(numerical=True,result=dict(target=(1.+step*y).tolist(),faces={}))
        a,b = case(h),case(-h)
        result = resolve.compare(item,a,b,[True,False])
        self.assertTrue(result['numerical'])
        self.assertFalse(result['accepted'])
        np.testing.assert_allclose(result['resolved'],y.mean(0),atol=1.e-12)
        np.testing.assert_allclose(result['difference'],-.1,atol=1.e-12)
        self.assertTrue(resolve.compare(item,a,b,[True,True])['accepted'])
        failed = resolve.compare(item,a,dict(numerical=False,error='ValueError'),[True,False])
        self.assertFalse(failed['accepted'])
        self.assertIsNone(failed['difference'])
        self.assertNotIn('resolved',failed)

    def test_transition_and_positivity_are_separate_vetoes(self):
        opening = np.zeros(27)
        X,V = [opening[None]]*5, [np.zeros((1,32))]*5
        table = {k:np.ones(1) for k in resolve.POSITIVE}
        t = SimpleNamespace(measure=lambda x,v:metric(1.e-10),allocation=lambda x,v:table)
        residual = SimpleNamespace(transition=[np.zeros(1) for _ in range(4)])
        with patch.object(resolve.pilot.obs,'_layout'), patch.object(resolve.pilot.obs,'faces',return_value={}), \
             patch.object(resolve.pilot.obs,'observables',return_value=np.zeros((8,5))), \
             patch.object(resolve.pilot.tangent,'residual',return_value=residual):
            self.assertTrue(resolve.inspect(t,X,V,1,opening,{})['numerical'])
            residual.transition[1][0] = 1.01e-8
            self.assertFalse(resolve.inspect(t,X,V,1,opening,{})['numerical'])
            residual.transition[1][0] = 0.
            table['consumption'][0] = 0.
            record = resolve.inspect(t,X,V,1,opening,{})
            self.assertFalse(record['numerical'])
            self.assertIsNone(record['target'])

    def test_missing_archive_and_unassessable_sign_remain_failures(self):
        audit = SimpleNamespace()
        with patch.object(audit,'verify',create=True,side_effect=FloatingPointError()) as verify:
            args = ({},{},'chi',.001)
            missing = resolve.signoff(audit,None,None,*args)
            verify.assert_not_called()
            self.assertEqual(missing,dict(signed=False,error='NoFinalTree'))
            rejected = resolve.signoff(audit,None,([],[]),*args)
            self.assertEqual(rejected,dict(signed=False,error='FloatingPointError'))

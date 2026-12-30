import unittest
from unittest.mock import patch
import numpy as np

from scripts.lc_evidence import dispatch_support_families as f


class FamilyChecks(unittest.TestCase):
    def test_late_layer(self):
        z = dict(merit=.02,raw=[.0001]*6+[.02],score=[.001]*7)
        self.assertTrue(f.eligible(z,.25,.01))
        self.assertFalse(f.eligible(z,.125,.01))
        z['score'][3] = .01
        self.assertFalse(f.eligible(z,1.,.01))

    def test_addresses(self):
        for j in range(3):
            parts = np.concatenate([np.arange(f.cut(i)[j].start,f.cut(i)[j].stop) for i in range(4096)])
            np.testing.assert_array_equal(parts,np.arange(8**(4+j)))

    def test_count_inner(self):
        v = dict(steps=[1.,.5])
        a = f.summary([[dict(local=dict(blocks=[v])),dict(corrected=True,local=dict(blocks=[v,v]))]])
        self.assertEqual(a,dict(inner_trials=0,blocks=3,attempts=2,adopted=1,corrections=6))

    def test_no_unnamed_child(self):
        with self.assertRaises(ValueError):
            f.roots(None,[],None,None,None,None)

    def test_never_accept_larger_parent_error(self):
        class Model:
            def measure(self,x,v):
                return dict(merit=.2,limit=.2,raw=[0.]*6+[.2],score=[0.]*6+[.2])
        trial = ([],[],[])
        goal = dict(limit=.1,merit=.1)
        with patch.object(f.kernel.feasible,'trial',return_value=trial),patch.object(
            f,'patch',return_value=([],[],dict(merit=.08,limit=.12))) as correction:
            _,_,m,log = f.search(Model(),None,[],[],None,goal)
        self.assertEqual(m,goal)
        self.assertEqual(len(log),11)
        self.assertEqual(correction.call_count,1)

    def test_capture_original(self):
        class Model:
            def measure(self,x,v):
                return dict(merit=.2,limit=.2,raw=[0.]*6+[.2],score=[0.]*6+[.2])
        trial = ([],[],[])
        goal = dict(limit=.1,merit=.1)
        with patch.object(f.kernel.feasible,'trial',return_value=trial),patch.object(
            f,'patch',return_value=([],[],dict(merit=.08,limit=.08))):
            _,_,m,log = f.search(Model(),None,[],[],None,goal)
        self.assertTrue(m['merit']<goal['merit'])
        self.assertTrue(log[-1]['corrected'])
        self.assertEqual(log[-1]['uncorrected']['limit'],.2)

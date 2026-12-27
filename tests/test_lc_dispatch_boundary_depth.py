"""Checks for the two-step warm-start comparison without private trees."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from scripts.lc_evidence import dispatch_boundary_depth as d


class TwoStep(unittest.TestCase):
    def test_distinct_grandparents_and_gaps(self):
        mask = d.addresses([7, 8, 191, 8**6-1])
        self.assertEqual(mask.size, 192)
        self.assertEqual(np.flatnonzero(mask).tolist(), [7, 8, 127, 191])
        for invalid in ([], [-1], [8**6], [0, 0], [3, 2], [True], [1.5]):
            with self.assertRaises(ValueError):
                d.addresses(invalid)

    def test_positions_can_change_without_count_change(self):
        x = [np.ones((8**j, 1)) for j in range(3)]
        v = [a.copy() for a in x]
        w = v[-1].copy()
        w[[0, 2]] = 0.
        t = SimpleNamespace(allocation=lambda a,b: dict(next_bonds=b),
                            m=SimpleNamespace(p=SimpleNamespace(debt_floors=[0.])))
        with patch.object(d.seed,'initialize',return_value=(w,dict(limit=.1))), \
                patch.object(d.base,'solve') as joint:
            c = d.diagnose(t,x,v,[0, 1])
        self.assertEqual([c['retained'],c['added']], [1,1])
        self.assertIsNone(c['combined'])
        joint.assert_not_called()

    def test_validate_initialization_and_stopping_gate(self):
        initial = dict(peak_at=[0,'raw',10],bound=1,limit=1.e-12,steps=[.5,1.],
                       dynamic_min=None,leaf_min=0.)
        frozen = dict(initial,dynamic_min=.1,limit=.2)
        trial = dict(stop='internal',initial=.2,steps=[1.],first_full=None,
                     final=dict(frozen,limit=1.e-12))
        c = dict(roots=1,leaves=64,initializer=initial,frozen=frozen,combined=trial)
        prior = dict(roots=1,leaves=64,depth=2)
        d.matched(c,2,prior)
        for change in (dict(steps=[.4]),dict(stop='cap'),dict(final=frozen),dict(initial=0.)):
            with self.assertRaises(ValueError):
                d.matched(dict(c,combined={**trial,**change}),2,prior)
        with self.assertRaises(ValueError):
            d.matched(c,2,dict(prior,roots=2))
        with self.assertRaises(ValueError):
            d.matched(dict(c,initializer=dict(initial,limit=.2)),2,prior)

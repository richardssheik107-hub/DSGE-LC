"""Candidate D uses whole generated cohorts, never residual-based selection."""
import unittest

import numpy as np

from scripts.lc_evidence import turn_grid as grid,turn_fit as train


class TurnGrid(unittest.TestCase):
    def test_all_directions_after_each_prefix(self):
        a = list(grid.schedules())
        b = list(grid.schedules())
        self.assertEqual(len(a),224)
        self.assertEqual(len(a)*8*len(grid.PLAN['steps_after']),7168)
        for (h,j,k,t),(x,y,z,r) in zip(a,b,strict=True):
            self.assertEqual((h,j,k),(x,y,z))
            np.testing.assert_array_equal(t,r)
            self.assertIn(k,range(1,16,2))
            np.testing.assert_array_equal(np.sort(t,axis=1),np.tile(np.arange(1,16,2),(5,1)))
        for j in range(7):
            for i in range(1,16,2):
                seq = [(h,t) for h,v,k,t in a if v==j and k==i]
                self.assertEqual([h for h,_ in seq],[54,59,63,63])
                self.assertFalse(np.array_equal(seq[-2][1],seq[-1][1]))

    def test_original_dimensions_and_tolerances(self):
        for key in ('raw','settlement','variant','steps','ridge'):
            self.assertEqual(grid.PLAN[key],grid.trainer.PLAN[key])
        self.assertEqual(grid.PLAN['source'],grid.joint.joint.PLAN['weights'])
        self.assertEqual(train.fit.size(train.PLAN['variant']),4484)
        self.assertEqual(train.PLAN['steps_after'],[2,3,4,5])

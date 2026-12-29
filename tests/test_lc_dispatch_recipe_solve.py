import copy
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_recipe_solve as q, dispatch_recipe_distance as d


class RecipePilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = q.read(q.PUBLIC)

    def test_valid(self):
        q.verify(self.record)
        self.assertEqual(self.record['steps'],68)
        self.assertEqual(self.record['edges'],299520)

    def test_partial(self):
        for key in ('numerical','pairs','achieved','financial','edges'):
            with self.assertRaises(ValueError):
                q.verify(dict(self.record,**{key:self.record[key]-1}))

    def test_nonconvergence(self):
        with self.assertRaises(ValueError):
            q.verify(dict(self.record,peak=1.00001e-8))

    def test_level(self):
        self.assertEqual(q.solver.next_step(0.,1.,False),(0.,.5))
        self.assertEqual(q.solver.next_step(0.,.5,True),(.5,.5))

    @staticmethod
    def case():
        return dict(financial=True,numerical=True,values=np.zeros((8,21)).tolist(),
                    checks=[dict(sign=i,passed=True,bad={},failed={},limit=1.e-11,branches=9360)
                            for i in (1,0)],books=[dict(passed=True,supported=[True]*8,
                            collateral_sign=i,j=1,repricing=np.zeros((8,2)).tolist()) for i in (1,-1)])

    def test_paired_book(self):
        z = self.case()
        self.assertEqual(d.match(z,0).shape,(8,21))
        with self.assertRaises(ValueError):
            d.match(z,1)
        for key,val in [('supported',[True]*7+[False]),('passed',False),('collateral_sign',1)]:
            v = copy.deepcopy(z)
            v['books'][1][key] = val
            with self.assertRaises(ValueError):
                d.match(v,0)
        z['values'][6][9] = .1
        with self.assertRaises(AssertionError):
            d.match(z,0)

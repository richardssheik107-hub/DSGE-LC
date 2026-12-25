import unittest
import numpy as np
from scipy.optimize import linprog
from scripts.lc_evidence import live_envelope as a


class Attainable(unittest.TestCase):
    def test_paired(self):
        x = np.array([[0.,1.],[1.,0.]])
        q = a.project(x,np.array([.25,.25]))
        self.assertAlmostEqual(q['lower'],.25)
        self.assertEqual(q['box'],0.)
        q = a.project(x,np.array([.25,.75]))
        self.assertLess(q['upper'],1.e-10)
        self.assertGreater(q['atom'],0.)

    def test_crosscheck(self):
        rng = np.random.default_rng(1215)
        for k in (2,3,4):
            for y in [np.zeros(k),np.ones(k)*2]:
                x = rng.normal(size=(65,k))
                lp = linprog(np.r_[np.zeros(len(x)),1.],
                    np.column_stack((np.vstack([x.T,-x.T]),-np.ones(2*k))),
                    np.r_[y,-y],np.r_[np.ones(len(x)),0.][None,:],[1.],method='highs')
                self.assertTrue(lp.success)
                q = a.project(x,y)
                self.assertAlmostEqual(q['lower'],lp.fun,places=7)
                self.assertAlmostEqual(q['upper'],lp.fun,places=7)

    def test_four_columns(self):
        q = a.read(a.OUT)
        a.combine(q['low'],q['high'])
        self.assertEqual(q['low']['tests'],2044)
        x = q['low']['results'][-4]['scores']
        self.assertEqual([x['all'][k] for k in ('outside','box','joint_only')],[13,4,9])
        self.assertEqual(x['PQ']['outside'],8)
        self.assertEqual(x['PQ']['joint_only'],4)

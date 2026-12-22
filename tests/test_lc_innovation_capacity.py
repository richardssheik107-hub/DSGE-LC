import copy
import unittest

import numpy as np

from scripts.lc_evidence import expiry_tail as tr

pw,ic = tr.pw,tr.pw.ic


class InventoryLimits(unittest.TestCase):
    def test_one_date_kernel(self):
        L = np.array([[[1.],[-.5],[.25]]])
        h = np.array([2.])
        z,point = ic.program(L,h)
        self.assertAlmostEqual(z['width'],4./1.75)
        self.assertAlmostEqual(point[0],1./1.75)

    def test_free_shifts(self):
        h = np.array([1.])
        y = np.array([-2.,1.,2.])
        L = np.array([[[1.],[0.],[0.]]])
        a,x = ic.program(L,h,y)
        b,z = pw.minimum(L,h,y+7.)
        self.assertAlmostEqual(a['required'],2.)
        self.assertAlmostEqual(b['gap'],1.)
        self.assertAlmostEqual(np.max(abs(z[:,-1])),1.)
        self.assertAlmostEqual(pw.minimum(L,h,y,0)[0]['gap'],0.)
        self.assertAlmostEqual(tr.solve(L,h,y,0,True)['required'],2.)
        self.assertAlmostEqual(tr.solve(L,h,y,0,False)['required'],0.)

    def test_tail_has_teeth(self):
        h = np.ones(1)
        L = np.array([[[.01],[.01],[1.],[.1]]])
        y = np.array([-1.,1.])
        z = tr.solve(L,h,y,0)
        u = tr.solve(L,h,y,2)
        self.assertGreater(u['required'],z['required'])

    def test_match_distinct_formulations(self):
        rng = np.random.default_rng(808)
        for _ in range(4):
            L = rng.standard_normal((3,5,3))
            h = rng.standard_normal(3)
            y = rng.standard_normal(5)
            score = ic.program(L,h,y)[0]['required']
            self.assertAlmostEqual(tr.solve(L,h,y,0)['required'],score,places=7)
            self.assertLessEqual(tr.solve(L,h,y,0,False)['required'],score+1e-8)
            a = pw.minimum(L,h,y)[0]['gap']
            self.assertEqual(a<1e-7,score<=1.+1e-7)

    def test_support(self):
        a = ic.validate(ic.read(ic.OUT))
        b = pw.validate(pw.read(pw.OUT))
        self.assertTrue(all(z['fixed']['69']['stock']['width']<.114 for z in a['cases']))
        self.assertTrue(all(z['results']['real_close']['triple']['gap']>.016 for z in b['cases']))
        self.assertEqual(sum(z['results']['real_close']['free_starts']['gap']<1e-7 for z in b['cases']),7)
        bad = copy.deepcopy(a)
        bad['cases'][0]['fixed']['20']['operation']['residual'] = .1
        with self.assertRaises(ValueError):
            ic.validate(bad)

    def test_sample_end(self):
        z = tr.validate(tr.read(tr.OUT))
        self.assertEqual(z['event']['count'],20)
        self.assertEqual(z['event']['end'],'2025-08-14')
        self.assertEqual(sum('skip_aug' in x['series'] for x in z['cases']),7)
        u = copy.deepcopy(z)
        u['cases'][0]['series']['all'][-1]['required'] = -1
        with self.assertRaises(ValueError):
            tr.validate(u)

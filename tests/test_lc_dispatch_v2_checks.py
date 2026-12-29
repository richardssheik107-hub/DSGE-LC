import unittest
import numpy as np

from scripts.lc_evidence import dispatch_v2_checks as vc


class JointDiagnostics(unittest.TestCase):
    def test_shared_interval(self):
        q = np.ones((1,8))
        mass = q/8.
        z = vc.cells(q,mass,(15.,15.,14.,14.,10.,20.))
        self.assertTrue(z['output'].all())
        self.assertFalse(z['convex'].any())
        z = vc.cells(q,mass,(14.,14.,14.,14.,10.,20.))
        self.assertTrue(all(a.all() for a in z.values()))

    def test_missing_march_leaf(self):
        masks = {d:(j<8,j<6) for j,d in enumerate(vc.DAYS)}
        data = {d:{k:np.ones((vc.N[d]//8,8),dtype=bool) for k in vc.CASES} for d in masks}
        groups = vc.production(data,masks,vc.DAYS[:2])
        self.assertEqual(groups['all']['convex']['parents'],232)
        data['2026-03']['convex'] = data['2026-03']['convex'][:-1]
        with self.assertRaises(ValueError):
            vc.production(data,masks,vc.DAYS[:2])

    def test_joint_price_overlap(self):
        z = dict(H=np.ones(3),far_I=np.array([1.,1.1,1.+1.5e-8]),far_D=np.ones(3),
                 d1_I=np.zeros(3),d1_D=np.zeros(3))
        self.assertEqual((vc.robust(z)>0.).tolist(),[False,True,False])
        z['far_D'][2] -= 1.5e-8
        self.assertGreater(vc.robust(z)[2],0.)

    def test_zero_spread_competitor(self):
        x = np.array([.01,-.02,.03])
        y = np.array([-.01,-.03,.00])
        z = vc.quote(x,y)
        self.assertEqual((z['wins'],z['sign']),(1,1))
        delta = list(((x-y)**2-y*y))
        self.assertAlmostEqual(z['mse_change'],sum(delta)/3)
        self.assertAlmostEqual(z['leave_one'][1],(sum(delta)-min(delta))/2)

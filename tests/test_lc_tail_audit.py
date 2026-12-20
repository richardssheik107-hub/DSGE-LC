import unittest

import numpy as np
from scripts.lc_evidence import tail_audit as t


class LongHorizon(unittest.TestCase):
    def test_oblique_limit(self):
        A = np.array([[1.,.25,0.],[0.,.5,0.],[0.,0.,.25]])
        proj,R,stats = t.projection(A,1)
        np.testing.assert_allclose(proj,[[1.,.5,0.],[0.,0.,0.],[0.,0.,0.]],atol=1.e-12)
        self.assertAlmostEqual(stats['radius'],.5)
        self.assertTrue(np.linalg.norm(proj-proj.T)>.1)
        np.testing.assert_allclose(proj@A,proj,atol=1.e-12)

    def test_mislabeled_neutral_and_explosive(self):
        with self.assertRaises(ValueError):
            t.projection(np.diag([1.,.5,.25]),2)
        with self.assertRaises(ValueError):
            t.projection(np.diag([1.,1.2,.25]),1)
        with self.assertRaises(ValueError):
            t.projection(np.array([[1.,1.,0.],[0.,1.,0.],[0.,0.,0.]]),1)

    def test_signed_continuation(self):
        x = t.sim.draws()
        self.assertEqual(x.shape,(16,120))
        self.assertEqual(t.ir.tapes().shape,(16,60))
        self.assertFalse(np.array_equal(x[:,:60],t.ir.tapes()))
        np.testing.assert_array_equal(np.unique(x),np.arange(16))

    def test_archive(self):
        data = t.validate(t.read(t.OUT))
        for name,v in data['cases'].items():
            p = v['projection']
            self.assertGreater(p['loading_floor'],.99)
            self.assertLess(p['reconstruction'],1.e-10)
            self.assertEqual(sum(r['requested'] for r in v['archive']['blocks']),30720)
            if v['archive']['passed']:
                for label,w in v['outcomes'].items():
                    for k in t.PLAN['linear']:
                        self.assertGreaterEqual(w[k]['mc_end'],0.)
                        self.assertAlmostEqual(w[k]['levels'][4],
                            t.read(t.ir.OUT)['reports'][name]['states'][0]['response'][label][k]['end'],12)

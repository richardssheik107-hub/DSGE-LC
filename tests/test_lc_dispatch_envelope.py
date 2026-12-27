import unittest
import numpy as np
from scripts.lc_evidence import dispatch_envelope as e


class EnvelopeTest(unittest.TestCase):
    def test_mixed_sign(self):
        lo,hi = e.envelope([-2,3],[[0,-1,.5,.75],[0,2,-1,-3]])
        np.testing.assert_allclose(lo,[-3,-1])
        np.testing.assert_allclose(hi,[-.75,5])

    def test_floor_cannot_be_double_counted(self):
        row = dict(free=-2.,prepared=1.,toll_change=.5,held=.5,physical=-.5,entitled=-1.5,output=1.)
        res = e.classify([row]*22,[[2.,.1]]*22,.5)
        self.assertEqual(res['solved']['draw_every_weight'],22)
        self.assertEqual(res['output_only']['can_build'],22)

    def test_zero_and_sign_deadband(self):
        r = e.summary([1,1,1],[-1.,0.,5.e-11],np.zeros((3,4)))
        self.assertEqual(r['draw_every_weight'],1)
        self.assertEqual(r['observed_build_no_increase'],3)
        self.assertEqual(r['volume_outside'],3)

    def test_different_endpoints_not_accepted(self):
        with self.assertRaises(ValueError):
            e.envelope([1.],np.zeros((1,8)))

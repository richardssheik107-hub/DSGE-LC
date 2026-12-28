import unittest
import numpy as np
from scripts.lc_evidence import dispatch_headroom_release as m


class Slots(unittest.TestCase):
    def test_one_line_full_admission_and_fixed_toll_mix(self):
        one=np.ones(3)
        target=np.array([4.25,3.6,3.6])
        values=(target,target,one,3.*one,5.*one,.5,.5*one,8.)
        flags,error=m.compare(values,one/3.,.5*one,(.1*one,2.*one),True)
        np.testing.assert_allclose(flags,[0.,0.,1.,1.,1.,1.,.5])
        self.assertLess(error,1.e-10)

    def test_protecting_the_original_gate_can_exclude_every_case(self):
        t=np.ones(3)
        values=(3.*t,3.*t,t,3.*t,4.*t,1.,t,10.)
        flags,error=m.compare(values,t/3.,t,(t,t),True)
        self.assertTrue(np.all(flags==0.))
        self.assertEqual(error,0.)

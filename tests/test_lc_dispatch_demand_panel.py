import unittest
import numpy as np
from scripts.lc_evidence import dispatch_demand_panel as p


class DemandTest(unittest.TestCase):
    def test_levels_and_target_have_different_signs(self):
        z=np.zeros((6,4))
        z[0]=[.04,.01,0.,.3]
        z[1]=[.02,.03,-.04,.05]
        z[2]=[.01,.04,-.1,-.01]
        np.testing.assert_allclose(p.transition(z,1),[-.02,.02,-.04,.05])
        np.testing.assert_allclose(p.transition(z,2),[-.01,.01,-.06,-.01])
        with self.assertRaises(ValueError):
            p.transition(z,0)

    def test_same_date_then_equal_weight(self):
        z=np.ones((7,4,4))
        z[:,0,1]=-5.
        s=p.summarize(z)
        self.assertEqual(s['dates']['price_up_output_down'],7)
        self.assertEqual(s['pairs']['price_up_output_up'],21)
        self.assertEqual(s['pairs']['price_up_output_down'],7)
        self.assertEqual(s['mean'][1],-.5)
        p.verify_entry(s,p.TARGET)
        s['dates']['positive'][0]=1
        with self.assertRaises(ValueError):
            p.verify_entry(s,p.TARGET)

    def test_no_truncation_or_substitution(self):
        v = np.zeros((7,4,len(p.NAMES)))
        for a in (v[1:],v[:,:3]):
            with self.assertRaises(ValueError):
                p.summarize(a)
        v[0,0,2]=np.nan
        with self.assertRaises(ValueError):
            p.summarize(v)

    def test_accounting_check_in_aggregate(self):
        v=np.zeros((7,4,len(p.NAMES)))
        v[:,:,7]=v[:,:,8]=v[:,:,13]=v[:,:,15]=v[:,:,18]=1.
        p.verify_entry(p.summarize(v),p.NAMES)
        v[:,:,17]=-.2
        with self.assertRaises(ValueError):
            p.verify_entry(p.summarize(v),p.NAMES)

    def test_precision_margin(self):
        self.assertEqual(p.directions(np.array([-2,-1,0,1,2])*p.EPS).tolist(),[-1,0,0,0,1])

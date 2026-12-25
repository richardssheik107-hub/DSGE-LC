from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import live_credit_report as a


class Credit(unittest.TestCase):
    def test_price_gap_or_bond_quantity(self):
        b = np.array([1.,0.,-.01,.2])
        g = np.array([0.,.3,.4,-.05])
        z = a.run.euler
        np.testing.assert_allclose(z(b,g,2.,.8,False),[0.,0.,-.01,-.05])
        np.testing.assert_allclose(z(b,g/.8,2.,.8,True),[0.,0.,-.005,-.0625])
        self.assertEqual(z(np.array([1.j]),np.array([.2]),1.,1.,True)[0],1.j)

    def test_terminal_consumption_cap(self):
        d = np.array([-.2,.1,0.,-.2])
        slack = np.array([0.,0.,.2,-.2])
        np.testing.assert_allclose(a.run.cap(d,slack,2.),[0.,.1,0.,.1])

    def test_matched_unmodified_tapes(self):
        obj = a.validate(a.read(a.OUT))
        self.assertEqual(len(obj['cases']),4)
        b = deepcopy(obj)
        b['cases'][0]['scenarios'][0]['records'].pop()
        with self.assertRaises(ValueError):
            a.validate(b)
        b = deepcopy(obj)
        b['cases'][1]['former']['signals']['demand_modes'] += 1
        with self.assertRaises(ValueError):
            a.validate(b)

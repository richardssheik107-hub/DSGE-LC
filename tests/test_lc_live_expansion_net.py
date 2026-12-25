from copy import deepcopy
import unittest
import numpy as np

from scripts.lc_evidence import live_expansion_net as m


class InstalledPlant(unittest.TestCase):
    def test_ramp(self):
        x = np.zeros((3,27))
        x[:,6] = 3.
        x[:,9] = np.arange(3)
        x[:,10] = 1.
        np.testing.assert_allclose(m.capacity(x,np.array([.25,.5])),[3.5,3.75,4.])

    def test_existing_growth(self):
        intensity,external = m.ratio(.03,1.11,0.,.03)
        self.assertAlmostEqual(intensity,1.11)
        self.assertAlmostEqual(external,0.)
        r,g = m.ratio(.05,.93,np.log(31/28),.03)
        self.assertAlmostEqual(r*np.exp(g)*31/28,.93)
        self.assertAlmostEqual(g,-.02)

    def test_retention(self):
        report = m.validate(m.read(m.OUT))
        bad = deepcopy(report)
        bad['runs'][0]['stats']['checked'] -= 16
        with self.assertRaises(ValueError):
            m.validate(bad)

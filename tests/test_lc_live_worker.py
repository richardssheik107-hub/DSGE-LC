from copy import deepcopy
import unittest
import numpy as np

from scripts.lc_evidence import live_worker as w


class WorkerContinuation(unittest.TestCase):
    def test_unmodified_or_excess(self):
        room = np.array([1.,0.,-.3,.2])
        log = np.array([0.,.12,.16,-.4])
        np.testing.assert_allclose(w.project(room,log,3.),[0.,0.,-.1,-.4])

    def test_derivative(self):
        a = np.array([.1,.6])
        b = np.array([.3,.1])
        e = 1.e-24
        slope = w.project(a+1j*e,b+2j*e,2.).imag/e
        np.testing.assert_allclose(slope,[.5,2.])

    def test_reuse_bound(self):
        data = w.validate(w.read(w.OUT))
        for key in ('reused','old_rejections','checked'):
            bad = deepcopy(data)
            bad['cases'][0]['computations'][key] -= 1
            with self.assertRaises(ValueError):
                w.validate(bad)

    def test_full_panel(self):
        data = w.validate(w.read(w.OUT))
        bad = deepcopy(data)
        bad['cases'][1]['panels'][0]['scores']['lag1']['joint'] = 0.
        with self.assertRaises(ValueError):
            w.validate(bad)

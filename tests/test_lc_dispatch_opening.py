from types import SimpleNamespace
import unittest
import numpy as np
from scripts.lc_evidence.dispatch_opening import screen


class OpeningTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(e=.25,late=.25,tau=.5,pickup_r=.09375,title_excluded=0.,
                                     loss=.99,guard_rho=.5,c0=SimpleNamespace(q=100.))
        self.state = np.zeros(27)
        self.state[[5,19]] = 40.
        self.fixed = .25*40/.99+.09375*40
        self.required = .5*.5*.75*40/.99

    def test_reject_before_running(self):
        self.state[18] = self.required-1.
        r = screen(self.model,self.state,(self.fixed+self.state[18])/100.)
        self.assertFalse(r['available'])
        self.assertAlmostEqual(r['gap'],-.01)

    def test_cover_recovers(self):
        self.state[18] = self.required+1.
        r = screen(self.model,self.state,(self.fixed+self.state[18])/100.)
        self.assertTrue(r['available'])
        self.assertAlmostEqual(r['needed'],(self.fixed+self.required)/100.)

    def test_cannot_omit_the_other_owners(self):
        self.state[18] = self.required+1.
        with self.assertRaises(AssertionError):
            screen(self.model,self.state,self.state[18]/100.)

    def test_near_tie_not_automatically_accepted(self):
        self.state[18] = self.required
        with self.assertRaises(ValueError):
            screen(self.model,self.state,(self.fixed+self.required)/100.)

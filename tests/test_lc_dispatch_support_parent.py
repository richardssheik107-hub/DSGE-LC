import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_parent as audit


class Parent(unittest.TestCase):
    def test_probabilities(self):
        c = np.array([1.,.01,.1,.2])
        child = np.tile(c,(8,1))
        self.assertLess(audit.budget(.99,c,child,1.),audit.E)
        child[:,2] *= 2.
        self.assertLess(audit.budget(.99,c,child,0.),audit.E)

    def test_single_atom(self):
        x = audit.floor(.99-audit.EPS,.4,[-.08,-.04,-.01])
        self.assertAlmostEqual(x['lower'],.1,places=12)
        self.assertAlmostEqual(x['ratio'][0],.8+audit.EPS/.1,places=12)
        self.assertGreater(min(x['gap']),0.)

    def test_bound_is_conditional(self):
        x = audit.floor(.99,.4,[-.08,-.04,-.01])
        y = audit.floor(9.9,.12,[-.08,-.04,-.01])
        self.assertGreater(x['gap'][-1],0.)
        self.assertLess(y['gap'][-1],0.)

    def test_public(self):
        self.assertEqual(len(audit.verify(audit.read(audit.PUBLIC))),2)

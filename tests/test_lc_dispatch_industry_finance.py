"""Tests that signs, omissions and rotation must use the same set of pairs."""
from unittest import TestCase
from scripts.lc_evidence import dispatch_industry_finance as mod


class StripChecks(TestCase):
    def setUp(self):
        row = dict(c=.5,u=.25,identity=0.,omitted=[],actual=.75,
                   prediction=dict(S=0.,A=.5,zero=0.,expanding=.25))
        self.sample = mod.strip.score([row,dict(omitted=['S','target'])])

    def test_pairs(self):
        mod.check(self.sample,2)
        with self.assertRaises(ValueError):
            mod.check(self.sample,1)

    def test_joint_rotation(self):
        self.sample['interaction'] *= -1
        with self.assertRaises(ValueError):
            mod.check(self.sample,2)

    def test_missing_flat(self):
        self.sample['methods']['S']['change']['flat'] = 0
        with self.assertRaises(ValueError):
            mod.check(self.sample,2)

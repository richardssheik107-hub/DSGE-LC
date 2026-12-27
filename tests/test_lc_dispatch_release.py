import copy
import unittest
from scripts.lc_evidence import dispatch_release as release


class DispatchReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=release.read(release.PUBLIC)

    def test_fixed_record(self):
        self.assertEqual(release.verify(self.r),
                         'f47f9c41550463608f58f83b1ab543d7e45afe4ca6345ebf507acfc8f93d051a')

    def test_missing_declaration(self):
        v=copy.deepcopy(self.r)
        v['guards']['i3_free']['both_half']['rejected_months']=0
        with self.assertRaises(ValueError):
            release.verify(v)

    def test_no_silent_support_loss(self):
        v=copy.deepcopy(self.r)
        v['union']['steel']['band']['full']['free']['joint']['all'][1]-=1
        with self.assertRaises(ValueError):
            release.verify(v)

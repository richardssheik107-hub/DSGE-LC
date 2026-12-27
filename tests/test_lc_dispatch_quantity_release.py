from copy import deepcopy
import unittest
from scripts.lc_evidence import dispatch_quantity_release as release


class QuantityReceiptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=release.read(release.PUBLIC)

    def test_complete_public_receipt(self):
        self.assertEqual(release.verify(self.r),
            '01089d64196d15d513c2ecb890fd3a748ad2a8d54fd4638e06e5f40aca1d5e7f')
        for k in ('inclusive','title'):
            z=self.r[k]
            self.assertEqual(z['calendar']['free']['0']['both']['positive'],0)
            self.assertGreater(z['boundary']['variable']['4']['down']['floor'],0.)
        self.assertEqual(self.r['title']['boundary']['variable']['4']['up']['positive'],0)

    def test_reject_overclaim_and_scope_change(self):
        a=deepcopy(self.r)
        a['title']['boundary']['variable']['4']['up']['positive']=5
        b=deepcopy(self.r)
        b['inclusive']['calendar']['batch']['4']['both']['span'][0]=0.
        c=deepcopy(self.r)
        c['counts']['replace_q']['fixed']['three']['bidirectional'][1]=19
        for bad in (a,b,c):
            with self.assertRaises(ValueError):
                release.verify(bad)

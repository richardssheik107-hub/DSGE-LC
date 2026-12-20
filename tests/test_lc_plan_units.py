import unittest

import numpy as np

from scripts.lc_evidence import plan_units as u


class TestVolumeHistory(unittest.TestCase):
    def test_public(self):
        v = u.validate(u.read(u.OUT))
        self.assertEqual([p['month'] for p in v['influence']['pair']],['2023-05','2023-06'])
        self.assertEqual(v['evidence']['may'],33556)
        p,q = v['influence']['pair']
        self.assertAlmostEqual(p['real'],np.log(33382/33556))
        self.assertAlmostEqual(q['real'],np.log(41123/36982))
        self.assertAlmostEqual(v['influence']['mixed_sensitivity'],
             v['influence']['full']+p['change']+q['change'])
        self.assertGreater(v['influence']['share'],.7)
        self.assertLess(abs(p['real']),abs(p['issued'])/10)
        self.assertAlmostEqual(v['comparisons']['old']['main'],u.read(u.er.OUT)['checks'][1]['main'])
        v['influence']['pair'][1]['difference'] = 4140
        with self.assertRaises(ValueError):
            u.validate(v)

    def test_same_denominator(self):
        t = u.read(u.OUT)['comparisons']
        self.assertLess(t['without_june']['tonnes'],t['without_june']['psd_high'])
        self.assertGreater(t['without_may']['tonnes'],t['without_may']['psd_high'])
        self.assertGreater(t['resolved']['print_range'][0],t['resolved']['psd_high'])
        self.assertEqual(t['old'],t['without_both'])

    def test_source_dates_and_conflict(self):
        r = u.read(u.OUT)
        pages = u.read(u.REF)['records']
        self.assertEqual(len(pages),5)
        self.assertEqual(len({v['sha256'] for v in pages}),5)
        self.assertLess(pages[0]['publication_bjt'],'2023-06-01')
        q = r['conflict']
        self.assertLess(q['maximum'],min(q['official_cn'],q['official_en']))
        self.assertGreater(q['minimum'],r['evidence']['later_base'])

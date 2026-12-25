import unittest
from copy import deepcopy
from scripts.lc_evidence import live_leaf_report as a
from scripts.lc_evidence.record import read


class EndRules(unittest.TestCase):
    def test_fixed_state(self):
        b = a.validate(read(a.OUT))
        s = b['probe']['record']
        self.assertTrue(b['probe']['control']['verified'])
        self.assertEqual(s['count'],128)
        self.assertEqual(s['before'][0]['bad']['net_fee'],128)
        self.assertGreater(s['after'][0]['net'],0.)
        self.assertFalse(s['after'][0]['bad'])

    def test_dynamic_checks(self):
        b = a.validate(read(a.OUT))
        self.assertGreaterEqual(len(b['results']),3)
        for r in b['results']:
            x = r['independent']
            if r['passed']:
                self.assertEqual(x['leaf']['nonpositive'],0)
                self.assertTrue(x['verified'])
            if r['score']:
                self.assertGreaterEqual(r['depth'],5)
                self.assertEqual(r['score']['windows'],14)
        e = deepcopy(b)
        e['results'][0]['artifact'] = 'unknown'
        with self.assertRaises(ValueError):
            a.validate(e)

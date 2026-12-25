import unittest
from copy import deepcopy

from scripts.lc_evidence import live_sharing as s


class TerminalRule(unittest.TestCase):
    def test_shared_children(self):
        r = s.validate(s.read(s.OUT))
        self.assertEqual(len(r['rows']),6)
        for a in r['rows']:
            self.assertTrue(0<=a['children']<=8)
            self.assertEqual(a['shared'] is not None,a['children']==8)

    def test_missing_comparison(self):
        b = deepcopy(s.read(s.OUT))
        b['rows'][0]['children'] -= 1
        with self.assertRaises(ValueError):
            s.validate(b)
        c = deepcopy(s.read(s.OUT))
        c['rows'].pop(3)
        with self.assertRaises(ValueError):
            s.validate(c)

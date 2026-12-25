from copy import deepcopy
import unittest

from scripts.lc_evidence import live_deep_credit as dc


class WholeTree(unittest.TestCase):
    def test_no_numerical_override(self):
        b = {'failed':{},'bad':{'net_fee':-1.}}
        self.assertFalse(dc.accepted(b,1.e-12))
        b['bad'] = {}
        self.assertFalse(dc.accepted(b,1.e-6))
        self.assertTrue(dc.accepted(b,1.e-12))

    def test_whole_history(self):
        data = dc.validate(dc.read(dc.OUT))
        for r in data['cases']:
            self.assertEqual(sum(a['n'] for a in r['initial']),299593)
            self.assertEqual(r['verification']['branches'],599184)
            self.assertEqual(sum(a['over'] for a in r['initial']),
                             64 if r['mode']=='free' else 0)
            self.assertTrue(r['reused']==(r['artifact']==r['previous']))
        bad = deepcopy(data)
        bad['cases'][0]['verification']['branches'] -= 1
        with self.assertRaises(ValueError):
            dc.validate(bad)

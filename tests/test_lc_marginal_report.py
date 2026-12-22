"""Check accounting and frozen-policy provenance without needing the local paths."""
import unittest
from copy import deepcopy

from scripts.lc_evidence import marginal_report as r
from scripts.lc_evidence.record import read


class FrozenMargins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = r.validate(read(r.OUT))

    def test_complete_and_distinct(self):
        a = self.v['cases']
        self.assertEqual(sum(g['passed'] for c in a.values() for g in c['groups'].values()),19432)
        self.assertEqual(len(set(v['policy'] for v in a.values())),5)
        self.assertTrue(all(c['accepted'] for c in a.values()))
        for tag in ('matched','second'):
            def score(k):
                return a[k]['groups'][tag]['score']
            self.assertGreater(score('214_all')['relative']['output'],0.)
            self.assertLess(score('124_all')['relative']['output'],0.)
            self.assertAlmostEqual(score('214_all')['route']['pq'],score('124_all')['route']['pq'])
            self.assertTrue(all(score(name)['chain']['now']<0 for name in a))

    def test_tampering(self):
        for key in ('payment','relative','hash','count','inventory','terms'):
            bad = deepcopy(self.v)
            c = bad['cases']['214_all']
            g = c['groups']['matched']
            s = g['score']
            if key=='payment':
                s['cash']['gap'] += .001
            if key=='relative':
                s['relative']['terms_p'][0] *= -1
            if key=='hash':
                c['policy'] = '0'*64
            if key=='count':
                g['passed'] -= 1
            if key=='inventory':
                s['inventory']['client'] = 0.
            if key=='terms':
                s['chain']['now'] *= -1
            with self.assertRaises(ValueError,msg=key):
                r.validate(bad)

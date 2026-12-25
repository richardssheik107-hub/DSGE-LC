import unittest
from copy import deepcopy
from scripts.lc_evidence import live_opening_report as a


class OpeningAudit(unittest.TestCase):
    def test_starts(self):
        obj = a.validate(a.read(a.OUT))
        self.assertEqual(len(obj['runs']),12)
        for r in obj['runs']:
            self.assertAlmostEqual(r['anchor'],.1415236563741772)
            steps = [v for v in r['trials'] if v['tag']=='april_primary']
            if r['depth']==3:
                self.assertEqual(r['reached'],1)
                self.assertTrue(steps and not any(x['accepted'] for x in steps))
            if r['depth']==4:
                self.assertTrue(any(x['accepted'] for x in steps))
            for v in r['trials']:
                if 'path' in v:
                    self.assertTrue(v['independent'])
                    self.assertEqual(sum(b['terminal'] for b in v['path']),1)
                    self.assertTrue(v['path'][-1]['terminal'])

    def test_targets(self):
        z = deepcopy(a.read(a.OUT))
        z['marks']['april_primary'] = z['marks']['median_total']+.01
        with self.assertRaises(ValueError):
            a.validate(z)
        r = a.read(a.OUT)
        r['runs'][0]['trials'][0]['accepted'] = False
        with self.assertRaises(ValueError):
            a.validate(r)

    def test_early_stop(self):
        with self.assertRaises(ValueError):
            a.steps([dict(opening=.2,reference=.1,passed=False)],dict(april_total=.75))

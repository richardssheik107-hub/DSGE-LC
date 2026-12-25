"""A disclosure check independent of the numerical solver acceptance tests."""
import unittest
from scripts.lc_evidence import live_release_lineage as pub
from scripts.lc_evidence.live_paired_public import blocked, seal


class Disclosure(unittest.TestCase):
    def test_every_release_dependency(self):
        graph = pub.audit()
        self.assertEqual(len(graph['numerical']),27)
        self.assertGreater(graph['unchanged_inputs'],800)
        for code in pub.ORDER:
            d = pub.read(pub.ROOT/pub.key(code))
            for path,sha in d['sha256_lf'].items():
                if path in graph['publication']:
                    self.assertEqual(sha,graph['publication'][path])

    def test_differencing(self):
        obj = {'runs':[{'panels':{'full':{'n':14,'simple':.7},'early':{'n':13,'simple':.8}}}]}
        reduced = pub.redact('plant_scale',obj)['runs'][0]['panels']
        self.assertEqual(reduced['early'],{'n':13})
        self.assertTrue(blocked(reduced['full']))
        self.assertEqual(reduced['full']['private_panel'],seal(obj['runs'][0]['panels']['full']))
        self.assertIn('simple',obj['runs'][0]['panels']['full'])

    def test_limited_overlap(self):
        for r in pub.read(pub.ROOT/pub.key('plan_clock'))['comparisons']:
            if r['sample']!='all':
                self.assertIn('rounded_total',r)
                self.assertNotIn('estimate',r)
                self.assertNotIn('leave_one',r)
        for z in pub.read(pub.ROOT/pub.key('arrival_market'))['cases']:
            for d in z['panels'].values():
                if d['n']<22:
                    self.assertEqual(set(d['scores']['none']),{'n','coarse'})

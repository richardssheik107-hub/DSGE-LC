"""Verify every published failure ledger, including the repeated-sign experiments."""
import unittest

from scripts.lc_evidence import feed_outcomes as fo
from scripts.lc_evidence.record import read

fd,fr = fo.fd,fo.fr


class TestReleaseBounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.review = read(fr.OUT)
        fr.check_hashes(cls.review,fr.FILES)
        cls.v = fd.validate(read(fd.OUT))
        cls.post = fo.validate(read(fo.OUT))

    def test_higher_order(self):
        by = self.review['by_order']
        self.assertEqual(set(by),{'5','6'})
        for key in fr.fj.CASES:
            a,b = [by[k][key] for k in ('5','6')]
            self.assertEqual(a['anchor'],b['anchor'])
            self.assertEqual(a['history'],b['history'][:-1])
            self.assertEqual(a['local']['tapes.csv'],b['local']['tapes.csv'])
            self.assertNotEqual(a['policy'],b['policy'])
            self.assertFalse(a['accepted'])
            self.assertEqual(b['accepted'],key.startswith('214_'))
            for g in (a,b):
                self.assertEqual(sum(o['requested'] for o in g['batches'].values()),2776)
                self.assertEqual([j['branches'] for j in g['direct']],[256]*3)
                for t,o in g['batches'].items():
                    self.assertEqual(o['failed_rows'],o['diagnostic']['rows'])
                    self.assertEqual(o['after_stop']+o['attempted'],o['requested'])
                    if not g['accepted']:
                        self.assertNotIn('periods',o)
        for n,want in [('5',(3247,3245)),('6',(97,97))]:
            data = [u['diagnostic'] for v in by[n].values() for u in v['batches'].values()]
            self.assertEqual(tuple(sum(u[k] for u in data) for k in ('rows','producer_above')),want)

    def test_no_trimming(self):
        for key,entries in self.v['cases'].items():
            u = self.review['by_order']['6'][key]
            for rule,r in entries.items():
                self.assertEqual(r['policy'],u['policy'])
                if rule=='projection':
                    continue
                self.assertFalse(r['complete'])
                self.assertEqual(r['groups']['constant']['batch']['requested'],1536)
                self.assertEqual(r['groups']['turn']['batch']['requested'],1536)
                self.assertEqual(r['groups']['fresh']['batch']['requested'],1920)
                self.assertGreater(r['groups']['constant']['batch']['failed_rows'],0)
                for name,g in r['groups'].items():
                    a = [g['windows'][t] for t in sorted(g['windows'],key=int)]
                    self.assertEqual(a[-1],g['batch'])
                    for l,h in zip(a,a[1:]):
                        self.assertLessEqual(l['failed_rows'],h['failed_rows'])
                        self.assertLessEqual(l['requested'],h['requested'])
                        self.assertLessEqual(l['peak'],h['peak'])
        bad = self.v['cases']['214_buffer_peak_4_joint_direct']['T6']['groups']['fresh']['batch']
        self.assertEqual((bad['failed_rows'],bad['first']),(1,71))
        self.assertGreater(bad['peak'],1.e-8)

    def test_projection_scope(self):
        for key,v in self.post['cases'].items():
            self.assertTrue(v['iid'])
            self.assertFalse(v['all_paths'])
            self.assertEqual(list(v['economics']),fo.EVAL)
            self.assertEqual(sum(v['groups'][k]['batch']['passed'] for k in ['impact',*fo.EVAL]),6232)
            for k in ['constant','turn']:
                self.assertGreater(v['groups'][k]['batch']['failed_rows'],0)
                self.assertEqual(v['groups'][k]['trigger']['date'],v['groups'][k]['batch']['first'])
            for tag,d in v['economics'].items():
                self.assertEqual(list(d['periods']),['short','extended'])
                self.assertLessEqual(d['accounts']['coordinates'],1.e-12)
                for obs in d['periods'].values():
                    self.assertEqual(obs['n'],len(fo.TAPES[tag]))
                    self.assertEqual([z[0] for z in obs['centered']],list(range(obs['n'])))


if __name__=='__main__':
    unittest.main()

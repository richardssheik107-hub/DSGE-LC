"""Release tests for the joint news, stock and short-window diagnostics."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import feed_sampling as st
from scripts.lc_evidence.record import read

fb,ff = st.fb,st.ff


class TestNewsWitness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.L = ff.validate(read(ff.OUT))
        cls.B = fb.validate(read(fb.OUT))
        cls.S = st.validate(read(st.OUT))

    def test_optimistic_and_median(self):
        group = self.L['cases']
        self.assertEqual(len(group),16)
        for w,n in [('short',0),('extended',3)]:
            self.assertEqual(sum(g['windows'][w]['all']['routes']['exact'] is not None
                                 for g in group.values()),n)
            for g in group.values():
                results = g['windows'][w]['all']
                for k in ['basis','warehouse','joint']:
                    self.assertIsNone(results[k]['exact'])
                self.assertGreater(results['routes']['errors']['median']['value'],.05)
        self.assertEqual(fb.candidates(self.L,.05),[self.S['witness']['key']])

    def test_certificate_tampering(self):
        a = deepcopy(self.L)
        x = next(iter(a['cases'].values()))['windows']['short']['all']['routes']['errors']['free']
        x['w'][0] += .01
        with self.assertRaises(ValueError):
            ff.validate(a)

    def test_published_measurements(self):
        self.assertTrue(self.B['target']['common_last'][0]>0>self.B['target']['common_last'][1])
        self.assertLess(max(self.B['target']['monthly']),0.)
        for by_group in self.B['windows'].values():
            for a in by_group.values():
                for table in a.values():
                    self.assertEqual(len(table),140)
                    self.assertGreater(min(x['value'] for x in table.values()),.001)
        for family in self.S['diagnostic']['monthly'].values():
            for part in family.values():
                self.assertEqual(part['ten']['below'][1],part['ten']['n'])
        self.assertEqual(self.S['diagnostic']['common_last']['tonnes']['full']['ten']['below'],[0,2])

    def test_normalized_cross_products(self):
        witness,data = st.responses(self.L)
        self.assertEqual(witness,self.S['witness'])
        maps = st.kernel(data)
        p,q,s = np.diff(maps[:,52:68,:3],axis=1).transpose(2,0,1)
        p,q,s = [v-v.mean(1,keepdims=True) for v in (p,q,s)]
        target = read(ff.qa.OUT)['sessions']['extended']['common_last'][-1]
        self.assertAlmostEqual((p*p).sum()/14.,1.,places=11)
        for x,y,col in [(p,q,7),(q,q,1)]:
            self.assertAlmostEqual((x*y).sum()/14.,target[col],places=10)
        self.assertGreater((s*q).sum(),0.)

    def test_counts(self):
        vals = list(self.S['counts'].values())
        for k,total in [('phys_neg_q',2385),('phys_below_month',33),('both_0',395),
                        ('both_6',464),('both_68',466),('with_signs_68',277)]:
            self.assertEqual(sum(v[k] for v in vals),total)
        self.assertEqual(st.PLAN['draws']*len(vals),65536)


if __name__=='__main__':
    unittest.main()

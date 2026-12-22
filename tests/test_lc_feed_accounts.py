"""Check the complete original and independent paired sign decompositions."""
import unittest

import numpy as np

from scripts.lc_evidence import feed_accounts as ac
from scripts.lc_evidence.record import read


class TestAccounts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = ac.validate(read(ac.OUT))
        cls.p = ac.sr.validate(read(ac.sr.OUT))

    def test_original(self):
        count = 0
        for key,u in self.v['cases'].items():
            for t,b in u['samples'].items():
                for label,x in b['periods'].items():
                    count += 1
                    r=x['cor']
                    self.assertGreater(min(r['pq'],r['ps'],r['qs']),0.)
                    self.assertFalse(x['four'])
                    if key.endswith('_buffer'):
                        direct = self.v['cases'][key[:-6]+'direct']['samples'][t]['periods'][label]['cor']
                        self.assertGreater(r['basis_now']-r['basis_ahead'],
                                           direct['basis_now']-direct['basis_ahead'])
                        self.assertEqual(r['basis_now']>r['basis_ahead'],not (key.startswith('same') and t=='second'))
                    else:
                        self.assertLess(r['basis_now'],r['basis_ahead'])
                    self.assertGreater(r['order_plan'],.94)
                    self.assertGreater(r['order_future_q'],.66)
                    self.assertLess(r['order_invoice'],0.)
                    for name in ('ps','qs'):
                        j = x['parts'][name]
                        self.assertAlmostEqual(j['client'],j['earmarked'],places=10)
                        self.assertGreater(j['client'],0.)
                        self.assertAlmostEqual(sum(j.values()),r[name],places=11)
                    for block in ('pq_schedule','ps_due','qs_due'):
                        self.assertAlmostEqual(sum(x['parts'][block].values()),r[block.split('_')[0]],places=10)
                    schedule=x['parts']['pq_schedule']
                    self.assertGreater(schedule['inherited'],0.)
                    self.assertLess(schedule['deviation'],0.)
                    if key.startswith('same'):
                        self.assertLess(x['parts']['ps']['inv'],0.)
                    else:
                        self.assertLess(x['parts']['qs']['inv'],0.)
        self.assertEqual(count,16)

    def test_new_cubes(self):
        n,count = 0,0
        for key,x in self.p['cases'].items():
            self.assertEqual(x['policy'],self.v['cases'][key]['policy'])
            self.assertEqual(x['correction'],self.v['cases'][key]['correction'])
            self.assertTrue(x['passed'])
            for g in x['groups'].values():
                n += g['counts']['passed']
                self.assertTrue(g['probe'])
            for tag,cohorts in x['analysis']['by_window'].items():
                for cohort,item in cohorts.items():
                    count += 1
                    p = item['pairs']
                    self.assertGreater(p['ps']['cor'],0.)
                    self.assertEqual(p['basis_now']['cor']>p['basis_ahead']['cor'],key.endswith('_buffer'))
                    for k in ['pq','ps']:
                        z = p[k]['modes']
                        self.assertGreater(z[1],0.)
                        self.assertLess(z[2],0.)
                        self.assertLess(abs(z[0])+sum(map(abs,z[4:])),8.e-5)
                    for k in ['ps','qs']:
                        b = item['blocks'][k]
                        np.testing.assert_allclose(b['earmarked'],b['client'],atol=1.e-11)
                self.assertEqual(cohorts['full']['per_path'],cohorts['first']['per_path']+
                                 cohorts['second']['per_path'])
        self.assertEqual((n,count),(35328,24))

    def test_separate_identity_from_association(self):
        item = self.p['cases']['214_buffer_peak_4_joint_buffer']['analysis']['by_window']['extended']['full']
        # Contributions use total stock volatility in the denominator; individual correlations do not.
        self.assertAlmostEqual(sum(item['blocks']['qs']['inv']),-.0590,delta=.0001)
        self.assertAlmostEqual(item['pairs']['qs']['cor'],.1685,delta=.0001)
        self.assertAlmostEqual(item['pairs']['ps']['cor'],.3536,delta=.0001)
        self.assertNotAlmostEqual(sum(item['blocks']['ps']['inv']),item['pairs']['p_free']['cor'],places=4)


if __name__=='__main__':
    unittest.main()

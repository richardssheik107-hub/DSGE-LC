"""Test released time windows and physical-cohort counts without private histories."""
import unittest

from scripts.lc_evidence import policy_calendar as pc, contract_hedge as h


class Calendars(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = {k:pc.validate(pc.read(v)) for k,v in pc.OUT.items()}
        cls.all = {k+'/'+name:x for k,c in cls.groups.items() for name,x in c['cases'].items()}

    def test_counts(self):
        self.assertEqual(len(self.all),66)
        self.assertEqual(len({v['policy'] for v in self.all.values()}),64)
        b = [w for v in self.all.values() for w in v['batches'].values()]
        self.assertTrue(all(v['accepted'] for v in self.all.values()))
        self.assertEqual(sum(z['passed'] for z in b),183216)
        self.assertLess(max(z['peak'] for z in b),9.69e-10)
        self.assertLess(max(z['settlement'] for z in b),1.06e-17)
        self.assertGreater(min(z['minimum_slack'] for z in b),.00128)
        self.assertEqual(len({v['batches']['matched']['shock_hash'] for v in self.all.values()}),1)
        self.assertLess(max(d['absolute'] for u in self.all.values() for d in u['direct']),3.64e-13)

    def test_changes(self):
        def count(tag,window):
            z = {k:v['batches'][tag]['results']['periods'][window] for k,v in self.all.items()}
            self.assertLess(max(abs(v['delta'][j]) for v in z.values()
                                for j in ('pq','ps','now','future','gap')),.00541)
            return {k for k,v in z.items() if pc.four(v['nonlinear']['cor'])}
        t = {'t/same_all_peak_4','t/same_all_early_4'}
        self.assertEqual(count('matched','short'),t)
        self.assertEqual(count('second','extended'),t)
        self.assertFalse(count('second','short'))
        self.assertEqual(count('matched','extended')-t,
                         {'q/same_all_equal_4','q/same_all_equal_1','r/same_all_equal_all_sum'})

    def test_contracts(self):
        data = pc.sc.validate(pc.read(pc.sc.OUT['r']))
        self.assertFalse(data['estimated'])
        for k,v in data['cases'].items():
            self.assertEqual(v['archive'],self.all['r/'+k]['archive'])

    def test_contract_basis(self):
        data = h.validate(h.read(h.OUT))
        for v in data['models'].values():
            r = v['results']['extended']
            self.assertGreater(r['methods']['projected']['need'],v['native'])
            self.assertLess(r['methods']['independent']['need'],v['native'])
            self.assertLess(r['methods']['minimum']['cover']['next'],15)

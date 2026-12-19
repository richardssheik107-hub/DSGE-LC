"""Pricing families and exact coverage of the two inherited output cases."""
import unittest
import numpy as np

from scripts.lc_evidence import prior_quote_report as a
from scripts.lc_evidence.record import read


class TestSiblings(unittest.TestCase):
    def test_compatible_sets(self):
        p = a.Parameters()
        m = a.coordinates(p)
        for k,v in m.items():
            self.assertEqual(v[k],(0,0,0,0))
            self.assertEqual(len(set(v)),16)
            self.assertTrue(all(all(x in (-2,0,2) for x in z) for z in v))
        points = sum(m.values(),[])
        self.assertEqual(len(set(points)),81)
        self.assertEqual(points.count((0,)*4),16)
        self.assertEqual(points.count((2,)*4),1)

    def test_raw_discounting(self):
        p = a.Parameters()
        g = np.random.default_rng(181)
        y = g.uniform(.05,.5,(16,4))
        v = g.uniform(.45,.50,16)
        st = dict(old_forward=.55,bonds=[-.05,-.1,-.05,.2])
        d = [dict(consumption=b,spot=j) for b,j in zip(y,v,strict=True)]
        z = a.previous({},p,st,d)
        self.assertAlmostEqual(z['min_abs_hull_gap'],.55-max(v),places=14)
        for k in range(5):
            c = g.uniform(.1,.4,4)
            sdf = p.beta*(y/c)**(-np.array(p.gamma))
            for i,field in enumerate(a.OWNERS,1):
                self.assertAlmostEqual(np.mean(sdf[:,i]*(v-.55)),
                                       z['gap_'+field]*np.mean(sdf[:,i]),places=13)

    def test_ledger_recovery_is_only_for_the_exact_old_source(self):
        for check in (a.edge,a.high_audit):
            old = a.ledger_fix.original_sources(check)
            fresh = a.fingerprints(check.FILES)
            self.assertEqual(set(old),set(fresh))
            self.assertTrue(all(old[k]==v or k.endswith('quote_check.py') for k,v in fresh.items()))
            self.assertNotEqual(old,fresh)
            a.ledger_fix.validate({'sha256_lf':fresh},check)
            log = dict(sha256_lf=old,indexer=a.fingerprints(a.ledger_fix.FILES))
            a.ledger_fix.validate(log,check)
            log['sha256_lf'][next(iter(old))] = 'different'
            with self.assertRaises(ValueError):
                a.ledger_fix.validate(log,check)

    def test_original_and_near(self):
        for path,target in ((a.EDGE,2.3),(a.OUT,2.5)):
            v = a.validate(read(path))
            self.assertEqual(v['q_multiple'],target)
            self.assertEqual(len(v['audits']),27)
            self.assertEqual(len(v['families']),16)
            self.assertEqual(v['baseline']['min_abs_hull_gap'],0.)
            self.assertEqual(sum(q['missing'] for q in v['families']),
                sum(2**(1+a.spec.TRIPLES[t['index']].count(0))*2
                    for t in v['audits'] if not t['passed']))
            for z in v['families']:
                if z['missing']:
                    self.assertNotIn('gap_I',z)
                else:
                    self.assertGreater(z['q_lower'],0.)
                    for name in a.OWNERS:
                        self.assertGreaterEqual(abs(z['gap_'+name])+1.e-13,z['min_abs_hull_gap'])


if __name__=='__main__':
    unittest.main()

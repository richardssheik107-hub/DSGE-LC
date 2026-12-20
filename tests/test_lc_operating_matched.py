"""No private arrays are required to cross-check the archived scorecards."""
import unittest

from scripts.lc_evidence import common_seven as s, operating_balances as b, operating_markets as markets
from scripts.lc_evidence.record import read


class Matched(unittest.TestCase):
    def test_no_t6_substitution(self):
        old = s.core.validate(read(s.core.OUT))
        first = s.rev.validate(read(s.rev.OUT))
        self.assertFalse(old['complete'])
        self.assertEqual(old['cases']['R26']['checks']['passed'],2205)
        self.assertFalse(first['joint'])
        self.assertEqual(sum(v['failed_rows'] for v in first['paths'].values()),259)
        self.assertTrue(s.op.validate(read(s.op.OUT))['joint'])

    def test_inventory_counts(self):
        target = s.validate(read(s.OUT))
        bal = b.validate(read(b.OUT))
        for k,v in target['cases'].items():
            w = bal['cases'][k]
            for g,r in w['counts'].items():
                for key in ['attempted','passed','domain_stops']:
                    self.assertEqual(r[key],v['paths'][g][key])
            self.assertLessEqual(max(w['maxima'].values()),1.e-11)
            if k!='O114':
                self.assertEqual(v['replay']['failures'],0)

    def test_calendar_bridge(self):
        target = s.validate(read(s.OUT))
        other = markets.validate(read(markets.OUT))
        for k,v in target['cases'].items():
            alt = other['cases'][k]
            self.assertEqual(alt['source']['archive'],v['archive'])
            self.assertEqual(alt['source']['policy'],v['policy'])
            z = alt['windows']['national']['pooled']
            for tag in ['now','lag']:
                for col,term in [('Q','total'),('K','effective'),('R','load')]:
                    self.assertAlmostEqual(z[tag+'_'+col],v['observations'][tag][term],11)

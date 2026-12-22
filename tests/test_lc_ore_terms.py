"""Portable checks for the filing docket and date/amount separation."""
from copy import deepcopy
import unittest

from scripts.lc_evidence import ore_terms as ore
from scripts.lc_evidence.record import read


class OreTests(unittest.TestCase):
    def test_scope(self):
        refs = ore.manifest()
        self.assertEqual(len({r['sha256'] for r in refs.values()}),11)
        self.assertEqual(sum(len(r['pages']) for r in refs.values()),33)
        self.assertEqual(refs['lrs24']['pages'],[1,3])
        self.assertGreater(refs['ys2']['publication'],'2025-09')
        self.assertGreater(refs['sc25']['publication'],'2025-09')

    def test_hull_is_not_a_weight(self):
        p = {('pil23',35):'uptotwomonthspriortoashipment twomonthperiodincludingthemonthofshipment'}
        rule = ore.clock(p)
        self.assertEqual(rule['period_months_if_contiguous'],[[-1,0],[0,1]])
        self.assertIsNone(rule['identified_weights'])
        p['pil23',35] = 'twomonthperiodaftershipment'
        with self.assertRaises(ValueError):
            ore.clock(p)

    def test_dates_and_volume(self):
        v = ore.validate(read(ore.OUT))
        for block,field,value in [('trade','trial','2025-10'),('trade','first_quarter','2025Q3'),
                                  ('contract','actual_by_customer',10831),
                                  ('trade','reported_within_sample',0),
                                  ('pricing','identified_weights',[.5,.5]),
                                  ('contract','limit_dmt',11855)]:
            bad = deepcopy(v)
            bad[block][field] = value
            with self.assertRaises(ValueError):
                ore.validate(bad)

    def test_rounding(self):
        v = ore.validate(read(ore.OUT))['trade']
        self.assertEqual(sum([121587,-62725,-1240753,-604999]),round(100*float(v['four_quarter_fair'])))
        self.assertEqual(v['first_amount'],'52967.62')
        self.assertNotEqual(v['first_amount'],v['first_fair'])


if __name__=='__main__':
    unittest.main()

import unittest
from copy import deepcopy
from scripts.lc_evidence import delivery_vintage as v


class LoginVintage(unittest.TestCase):
    def test_separate_versions(self):
        r = v.verify()
        self.assertEqual(r['selection'],[179,233])
        self.assertEqual(r['selected_articles'],[98,120])
        self.assertEqual(sum([r['body'],r['open_abstracts'],r['doubt']]),181)
        old = v.rows(v.CAT/'month_coverage.csv')
        new = v.rows(v.LATEST/'month_coverage.csv')
        self.assertEqual([a['month'] for a,b in zip(old,new,strict=True) if a!=b],
                         ['2026-09','2026-10','2026-11'])

    def test_counts_cannot_substitute_for_values(self):
        r = v.read(v.OUT)
        for key in ['amounts','changed_amounts','prior_secondary','retest_added','body','open_abstracts']:
            bad = deepcopy(r)
            bad[key] += 1
            with self.assertRaises(ValueError):
                v.validate(bad)

    def test_release_flags_not_a_longer_market_panel(self):
        report = v.rows(v.LATEST/'month_coverage.csv')
        self.assertEqual(max(t['month'] for t in report if t['market']),'2026-06')
        self.assertEqual(max(t['month'] for t in report if t['actual']),'2026-11')
        self.assertEqual(max(t['month'] for t in report if t['plan']),'2026-12')
        series = v.mapped(v.rows(v.LATEST/'survey_coverage.csv'),'专题')
        self.assertEqual(series[v.WEEK]['新增筛选项'],'28')
        self.assertEqual(series['澳矿发运至中国']['新增筛选项'],'0')
        self.assertEqual(series['碳酸锂月耗用']['新增筛选项'],'1')

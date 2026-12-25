import unittest

from scripts.lc_evidence import live_survey_comparator as t


class SurveyComparator(unittest.TestCase):
    def test_minimum_change_needs_disjoint_intervals(self):
        a = dict(upper=.1,lower=.098)
        self.assertEqual(t.compare(a,dict(upper='.097',lower='.096')),'smaller')
        self.assertEqual(t.compare(a,dict(upper='.11',lower='.101')),'larger')
        self.assertEqual(t.compare(a,dict(upper='.11',lower='.099')),'close')

    def test_switch_counts_and_integrity(self):
        report = t.validate(t.read(t.OUT))
        cases = report['cases']
        self.assertEqual(sum(c['counts'].get('excluded_possible',0) for c in cases),0)
        for o,count in [(False,1),(True,21)]:
            self.assertEqual(sum(c['counts'].get('possible_excluded',0) for c in cases
                                 if c['omissions']==o),count)
        cases[0]['counts']['larger'] += 1
        with self.assertRaises(ValueError):
            t.validate(report)

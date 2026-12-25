import unittest
from scripts.lc_evidence import live_timed_report as report
from scripts.lc_evidence.record import read


class TimedTrees(unittest.TestCase):
    def test_targets(self):
        a = report.validate(read(report.OUT))
        self.assertCountEqual(report.P['entries'],report.src.alt.TARGET)
        for ix,mode,term in report.design():
            rows = [r for r in a['rows'] if (r['ix'],r['mode'],r['term'])==(ix,mode,term)]
            self.assertEqual([r['depth'] for r in rows],list(range(1,len(rows)+1)))
            self.assertTrue(rows[0]['passed'])
            for row in rows:
                if row['passed']:
                    self.assertLess(row['transition'],1.e-10)
                    self.assertEqual(len(row['zero']),row['depth']+1)
                    self.assertEqual(bool(row['positions']),mode=='near')
                    self.assertEqual(bool(row['root'].get('down')),ix in (29,31))

    def test_no_discarding_stopped_tree(self):
        a = read(report.OUT)
        a['rows'].pop(0)
        with self.assertRaises(ValueError):
            report.validate(a)

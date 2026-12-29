"""#738. No commercial rows or private PDF reader needed."""
from copy import deepcopy
import unittest

from scripts.lc_evidence import dispatch_downstream_evidence as e


class DownstreamTests(unittest.TestCase):
    def test_uncertain_direction_including_shared_endpoint(self):
        self.assertEqual(e.direction((1, 2), (2, 4)), 0)
        self.assertEqual(e.direction((1, 2), (2.1, 3)), 1)
        self.assertEqual(e.direction((3, 5), (1, 2)), -1)
        with self.assertRaises(ValueError):
            e.direction((4, 2), (0, 1))

    def test_denominator_distinguishes_days_and_volume(self):
        self.assertEqual(e.compare_days(100., 10., 300., 30), 0)
        self.assertEqual(e.compare_days(100., 10., 290., 30), 1)
        self.assertEqual(e.compare_days(100., 10., 310., 30), -1)
        self.assertEqual(e.compare_days(100., 10., 290., 30, radius=.5), 0)
        with self.assertRaises(ValueError):
            e.compare_days(100., .05, 300., 30)

    def test_dated_coverage_requires_same_label(self):
        series = ['2025-03', '2025-04', '2025-05']
        stock = {d: dict(date=d+'-26', downstream_t='100') for d in series}
        days = {d: dict(date=d+'-26', down_days='10') for d in series}
        days['2025-05']['date'] = '2025-05-27'
        use = {d: dict(value='300') for d in series}
        counts = e.denominators(stock, days, use, {'2025-04'})
        self.assertEqual(counts['all']['n'], 2)
        self.assertEqual(counts['scored']['n'], 1)
        self.assertEqual(counts['all_strict']['overlap'], 1)
        self.assertEqual(counts['scored_strict']['n'], 0)

    def test_monthly_selection_does_not_interpolate_missing_months(self):
        labels = ['2025-03-20','2025-01-31','2025-03-01']
        selected = e.last([dict(date=k) for k in labels])
        self.assertEqual(list(selected), ['2025-01','2025-03'])
        self.assertEqual(selected['2025-03']['date'], labels[0])
        with self.assertRaises(ValueError):
            e.last([dict(date=labels[0])]*2)

    def test_columns_and_forecast_guard(self):
        self.assertEqual(e.table_row('S M M 总 库 存 吨 77 38','SMM总库存',2), [77,38])
        self.assertEqual(e.table_row('材料厂库存 3,500.00 91.00','材料厂库存',2), [3500,91])
        for line in ['材料厂库存 3 4E','材料厂库存 3 4 5','材料厂库存 7 8\n材料厂库存 1 2']:
            with self.assertRaises(ValueError):
                e.table_row(line, '材料厂库存', 2)

    def test_portable_result_excludes_missing_levels_and_detail(self):
        result = e.read(e.PUBLIC)
        e.verify(result)
        for edit in ({'chart': 0}, {'raw_tonnes': 1}, {'quality': ['strict','strict']}):
            altered = deepcopy(result)
            altered['windows']['2026-03'].update(edit)
            with self.assertRaises(ValueError):
                e.verify(altered)

    def test_calendar_and_source_guards(self):
        for key, value in [('source','wrong'),('id',700)]:
            altered = e.read(e.PUBLIC)
            altered[key] = value
            with self.assertRaises(ValueError):
                e.verify(altered)


if __name__ == '__main__':
    unittest.main()

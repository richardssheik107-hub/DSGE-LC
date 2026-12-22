"""Portable checks only. No licensed path or issuer archive is read here."""
import copy
import unittest
from unittest.mock import patch

from scripts.lc_evidence import plant_actuals as pa


class PlantActuals(unittest.TestCase):
    def test_calendar_minimum_and_integer_gap(self):
        # 2.5 days required twice but only five whole operating days.
        cont, integer, fixed = pa.gap(2.5, 2.5, 57, 365)
        self.assertEqual((cont, integer, fixed(28)), (0., .5, .5))
        with self.assertRaises(ValueError):
            fixed(25)
        for h in range(63):
            cont, integer, _ = pa.gap(15.3, 57.3, h, 365)
            brute = min(max(0., 15.3 - i) + max(0., 57.3 - j)
                        for i in range(32) for j in range(32) if i + j == 62 - h)
            self.assertAlmostEqual(integer, brute)
            self.assertAlmostEqual(cont, max(57.3 - 31, 72.6 - 62 + h))
        with self.assertRaises(ValueError):
            pa.gap(12, 1, -1, 365)

    def test_unrealized_outage(self):
        rec = pa.jiangte()
        self.assertTrue(rec['confirmed_stop'])
        self.assertIsNone(rec['restart_date'])
        self.assertIsNone(pa.PLAN['actual_days'])
        self.assertAlmostEqual(rec['equivalent_days'], 365 - 366 * 13610.03 / 15485.23)
        self.assertLess(rec['relative_daily_if_plan'], 1.)
        self.assertEqual(rec['annual_t']['2024'][-1], rec['annual_t']['2025'][0])

    def test_independent_round_trip(self):
        v = pa.product_calendar()
        self.assertEqual(v['rate_from_2025_t_per_year'], dict(LC=12750, OH=15000))
        a, b = v['windows'].values()
        self.assertEqual((a['OH']['days'], a['elapsed_days'], a['LC']['days']), (167, 45, 153))
        self.assertEqual((b['LC']['days'], b['elapsed_days'], b['OH']['days']), (66, 39, 76))
        for p, low in [('OH', 1885.305), ('LC', 448.115)]:
            self.assertEqual(a[p]['conditional_switched_output_t'][0], 0)
            self.assertAlmostEqual(b[p]['conditional_switched_output_t'][0], low)
            self.assertAlmostEqual(b[p]['daily_prorated_base_error_t'], -15000 * 1.5 / 365)
        self.assertAlmostEqual(a['extra_capacity_if_instant_t'], 12750 * 45 / 365)
        self.assertAlmostEqual(b['extra_capacity_if_instant_t'], 15000 * 39 / 365)

    def test_archive_disagreement(self):
        entry = pa.src.REGISTRY['y7']
        corrupt = copy.deepcopy(entry['anchors'])
        corrupt['65'][1] = '9,805.487,948.1381.06%'
        with patch.dict(entry, {'anchors': corrupt}):
            with self.assertRaisesRegex(ValueError, 'y7 65'):
                pa.product_calendar()

    def test_ledger_and_relative_error(self):
        v = pa.brine()
        lc, k = v['products'].values()
        self.assertAlmostEqual(lc['implied_end_t'], 289.19)
        self.assertAlmostEqual(k['implied_end_t'], -113.52)
        self.assertAlmostEqual(k['net_unexplained_min_t'], 113.505)
        self.assertAlmostEqual(v['concentrate_implied_t'], 343.80)
        err = v['min_relative_fixed_ratio_error']
        self.assertAlmostEqual((13346 - .005) / (656.51 + .005) * (1 - err),
                               (32665 + .005) / (2263.70 - .005) * (1 + err))
        self.assertGreater(err, .16)

    def test_extract_all_cases_by_month(self):
        # Minima in the first and last month deliberately come from different cases.
        data = []
        ref = {'cases': {}}
        for i, key in enumerate(pa.PLAN['cases']):
            vals = (50.9 + i, 51.2 + i, 65.1 - i)
            ref['cases'][key] = dict(uncovered=3, highest=max(vals), second=vals[1],
                                     toward_mica=0, toward_sc=3, ambiguous=0)
            for t, month in enumerate(pa.PLAN['periods']):
                data.append(dict(name=key, month=month, index=str(30 + t), lower=str(vals[t]),
                                 signed='-1', check='0', positive='', negative='1'))
        self.assertEqual(list(pa.extract(data, ref).values()), [50, 51, 60])
        with self.assertRaises(ValueError):
            pa.extract(data[:-1] + [data[0]], ref)
        with self.assertRaises(ValueError):
            pa.extract([dict(data[0], positive='.5'), *data[1:]], ref)

    def test_public(self):
        report = pa.validate(pa.read(pa.OUT))
        s = report['summary']
        self.assertEqual((s['disclosures']['documents'], s['disclosures']['pages']), (17, 30))
        c = s['calendar']
        self.assertEqual(c['hypothetical_split'], [7, 19])
        self.assertAlmostEqual(c['outside_jul_aug_t']['planned_split'], (102020 * 31 - 45000 * 12) / 365)
        self.assertAlmostEqual(c['required_single_annual_t_26'], (21886 + 102020) * 31 / 36)
        self.assertAlmostEqual(c['outside_sep_t_no_outage'], (132401 - 45000) * 30 / 365)
        s['plan']['actual_days'] = 26
        with self.assertRaises(ValueError):
            pa.validate(report)

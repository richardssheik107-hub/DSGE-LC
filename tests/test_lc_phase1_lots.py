"""The tolling lot, exchange, subsequent resale and LC orders must stay separate."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'scripts/lc_phase1/firm_lots.py'
spec = importlib.util.spec_from_file_location('firm_lots', LIB)
lots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lots)


class LotReview(unittest.TestCase):
    def test_source_only_and_rounding(self):
        subprocess.run([sys.executable, '-B', '-X', 'utf8', str(LIB)], cwd=ROOT, check=True,
                       stdout=subprocess.PIPE, timeout=20)
        a = lots.review(lots.read())
        self.assertEqual([a[k] for k in ('files', 'pages', 'distinct_cases', 'processed_lots')], [5, 19, 3, 1])
        self.assertLess(abs(a['fee_rounding_difference_yuan']), a['fee_half_step_yuan'])
        self.assertEqual(a['fee_rounding_difference_yuan'], 1030)
        self.assertEqual(a['cogs_parts_less_total_wan'], '0.01')
        self.assertEqual(a['cogs_ex_contract_loss_wan'], '89605.68')
        self.assertIsNone(a['actual_unit_resource_cost'])
        self.assertEqual(a['direct_monthly_observations_added'], 0)

    def test_wrong_lot_or_swapped_denominator_rejected(self):
        for k, v in [('ore_basis','dry'), ('grade_pct',5), ('ore_t_approx',20871),
                     ('product_t',800), ('fee_yuan_kg','42.90'), ('processed_year',2021)]:
            with self.subTest(k=k):
                r = lots.read()
                r['svolt'][k] = v
                with self.assertRaises(ValueError):
                    lots.review(r)

    def test_order_and_delivery_dates(self):
        r = lots.read()
        self.assertEqual(lots.review(r)['quote_to_delivery_months'], [[2,3],[2]])
        r['svolt']['finished_product_orders'][1]['quote'] = '2022-12'
        with self.assertRaises(ValueError):
            lots.review(r)
        r = lots.read()
        r['svolt']['finished_product_orders'][0]['discount'] = '0.88'
        with self.assertRaises(ValueError):
            lots.review(r)

    def test_income_statement_and_impairment_are_distinct(self):
        for group, field in [('jiangte_2019_wan_yuan','contract_loss'), ('jiangte_2019_wan_yuan','depreciation'),
                             ('tinci','inventory_impairment_2019_wan')]:
            r = lots.read()
            r[group][field] = '0.00'
            with self.assertRaises(ValueError):
                lots.review(r)
        with self.assertRaises(ValueError):
            lots.matches('其他交易', '碳酸锂')

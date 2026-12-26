"""Portable tests for production-scope differences and signed source coverage."""

from fractions import Fraction as F
import unittest

from scripts.lc_evidence import delivery_recycling as recycling
from scripts.lc_evidence.record import read


class DeliveryRecyclingTest(unittest.TestCase):
    def test_remaining_gap_after_same_source_recovery(self):
        tonghui = {'2025-01': (40, 35, 25, 20), '2025-02': (42, 36, 22, 30)}
        mysteel = {'2025-01': (F(115), F(1, 2)), '2025-02': (F(116), F(1, 2))}
        result = recycling.compare(mysteel, tonghui, ['2025-01', '2025-02'])
        self.assertEqual(result['steel_less_primary']['positive'], 2)
        self.assertEqual(result['steel_less_four_routes']['negative'], 2)
        self.assertEqual(result['four_routes_reduce_point_growth_gap'], 0)
        self.assertEqual(result['four_route_growth_gap_outside_rounding'], 1)

    def test_shared_endpoint_and_no_gap_chain(self):
        a = recycling.rate((F(12), F(1)), (F(10), F(0)))
        b = recycling.rate((F(10), F(1)), (F(10), F(0)))
        self.assertFalse(recycling.disjoint(a, b))
        self.assertEqual(recycling.direction(0, 2), 'indeterminate')
        tonghui = {'2025-01': (40, 35, 25, 20), '2025-03': (42, 36, 22, 30)}
        mysteel = {'2025-01': (F(115), F(1, 2)), '2025-03': (F(116), F(1, 2))}
        with self.assertRaisesRegex(ValueError, 'gaps'):
            recycling.compare(mysteel, tonghui, ['2025-01', '2025-03'])

    def test_article_notes_and_labeled_route_levels(self):
        absent = '<div id="article-content"><p>回收端开工平稳，碳酸锂总产量为100吨。</p><img src="chart.png"/></div>'
        body = '<div id="article-content"><p>辉石料产量50吨，锂云母碳酸锂产量20吨，盐湖碳酸锂实产20吨，回收料产量10吨。</p></div>'
        flags = recycling.body_evidence(absent.encode())
        self.assertTrue(flags['body'] and flags['images'] and flags['recovery_note'])
        self.assertFalse(flags['recovery_level'] or flags['inline_image'])
        self.assertTrue(recycling.body_evidence(body.encode())['all_routes'])

    def test_public_receipt(self):
        receipt = recycling.verify(read(recycling.OUT))
        self.assertEqual(receipt['article_audit']['recovery_level'], 0)
        self.assertEqual(receipt['article_audit']['body'], 26)
        self.assertEqual(receipt['article_audit']['logged_total_and_plan'], 3)
        self.assertEqual(receipt['aggregate']['main']['steel_less_four_routes']['negative'], 15)
        self.assertEqual(receipt['aggregate']['main']['four_route_growth_gap_outside_rounding'], 21)
        extended = receipt['aggregate']['extended']
        self.assertEqual(extended, dict(levels=28, changes=27))
        extended['steel_less_primary'] = {'positive': 10}
        with self.assertRaisesRegex(ValueError, 'Only disclose coverage'):
            recycling.verify(receipt)
        self.assertEqual(receipt['continuity']['tonghui_routes']['levels'], 43)


if __name__ == '__main__':
    unittest.main()

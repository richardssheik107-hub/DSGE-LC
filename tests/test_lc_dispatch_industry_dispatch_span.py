import unittest
import numpy as np

from scripts.lc_evidence import dispatch_industry_dispatch_span as span


class DispatchSpan(unittest.TestCase):
    def test_four_endpoints(self):
        days = ['2024-01', '2024-02', '2024-03', '2024-04']
        panel = {d: dict(imports=7, exports=4) for d in days}
        stock = {d: dict(prints=[dict(sha256='a')]) for d in days}
        self.assertEqual(span.classify(days, panel, stock), 'strict')
        stock[days[-1]]['prints'][0]['sha256'] = 'b'
        self.assertEqual(span.classify(days, panel, stock), 'stock_print_break')
        stock[days[-1]]['prints'][0]['sha256'] = 'a'
        panel[days[0]] = dict(primary=9)
        self.assertEqual(span.classify(days, panel, stock), 'missing_prior_crosscheck')
        panel[days[1]].pop('exports')
        self.assertEqual(span.classify(days, panel, stock), 'no_flow_coverage')

    def test_missing_rows_and_open_month(self):
        self.assertEqual(span.table('header\n2024/2/29 1 2', 'header', 2)['2024-02'], ['1', '2'])
        for raw in ('2024/2/28 1 2', '2026/8/31 1 2', '2024/2/29 1',
                    '2024/2/29 1 2\n2024/2/29 1 2'):
            with self.assertRaises(ValueError):
                span.table('header\n'+raw, 'header', 2)

    def test_fixed_does_not_follow_from_nonnegative_receipts(self):
        r = np.array([10., 8., 8., 8.])
        c = np.array([5., 6., 6., 6.])
        q, m, x = np.ones(3), np.ones(3), np.zeros(3)
        v = np.ones(1)
        u = np.ones((1, 3))
        self.assertEqual(span.fixed_test((r, r, c, c), q, q, m, x, u, v, v), 'seller_or_total')
        self.assertEqual(span.fixed_test((r, r, c[::-1], c[::-1]), q, q, m, x, u, v, v), 'buyer')
        with self.assertRaises(ValueError):
            span.fixed_test((r*0+8, r*0+8, c, c), q, q, m, x, u, v, v)

    def test_positive_pickup_and_trade_caps(self):
        # Inventory falls by two tonnes on the first step. One tonne at
        # most is consumed locally. The rest requires an export at the plant.
        rows = [dict(total=(10., 10.), refinery=(5., 5.), downstream=(5., 5.))]
        rows.extend([dict(total=(8., 8.), refinery=(4., 4.), downstream=(4., 4.))]*3)
        ones = np.ones((8, 4))
        data = dict(q=ones*2, picked=ones, flex=ones)
        q = np.ones((4, 2))*2
        proofs, counts = span.evaluate(data, rows, q, np.ones(3), np.ones(3)*2)
        self.assertEqual(counts['full']['paths'], 8)
        self.assertEqual(counts['no_x']['paths'], 0)
        self.assertEqual(counts['no_m']['paths'], 8)
        self.assertEqual(counts['closed']['paths'], 0)
        flow = proofs['full']['locations']
        self.assertTrue((np.array(flow['flex']) >= -1.e-8).all())
        self.assertTrue((np.array(flow['exports'])[:, 0] > 1.8).all())
        data['picked'][0, 2] = 0.
        with self.assertRaises(ValueError):
            span.evaluate(data, rows, q, np.ones(3), np.ones(3)*2)

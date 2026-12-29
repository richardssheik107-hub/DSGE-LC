"""#741. Synthetic inventories and edition comparisons without licensed levels."""
from copy import deepcopy
import unittest

from scripts.lc_evidence import dispatch_transfer_evidence as t


def panel():
    data = {}
    for i, d in enumerate(t.triple('2025-08')):
        data[d] = dict(R=140-20*i, C=40+20*i, O=90-10*i, T=270-10*i,
                       Q=200, M=70, X=20, N=50, S=250, D=300, B=280, I=20)
    return data


class TransferTests(unittest.TestCase):
    def test_unbroken_months_and_forecast_cutoff(self):
        header = '单位 2 0 2 4 年 12 月 2025 年 1 月 2月 E'
        self.assertEqual(t.calendar(header, '2024-12', '2025-01', 1), ['2024-12', '2025-01'])
        for bad in (header.replace('2025', '2024'), header.replace('2月 E','3月 E'),
                    header.replace(' E',''), header.replace('1 月','1 月 E')):
            with self.assertRaises(ValueError):
                t.calendar(bad, '2024-12', '2025-01', 1)

    def test_exclude_forecast_even_with_extra_inventory(self):
        row = panel()['2025-08']
        fields = t.STOCK | t.FLOW
        page = ['国内碳酸锂供需平衡表', '单位 2025年8月 9月 E']
        for k, name in fields.items():
            prefix = '其中：' if k == 'O' else ''
            page.append(f'{prefix}{name} 吨 {row[k]} 999')
        page.append('交易所仓单库存 吨 999 999')
        spec = dict(first='2025-08', last='2025-08', forecasts=1, extra_stock=1)
        self.assertEqual(t.parse('\n'.join(page), spec), {'2025-08':row})
        with self.assertRaises(ValueError):
            t.parse('\n'.join(page), dict(spec, extra_stock=0))

    def test_aggregate_trades_supply_and_demand_identities(self):
        item = panel()['2025-07']
        t.identities(item)
        for key in t.STOCK | t.FLOW:
            with self.subTest(key=key), self.assertRaises(ValueError):
                t.identities({**item, key:item[key]+1})

    def test_recipient_change_is_distinct_from_aggregate_change(self):
        state = t.transfers(panel(), '2025-08', .5)
        self.assertEqual(state['RC'], [0,0,0])
        self.assertEqual(state['CO'], [1,1,1])
        self.assertEqual(state['RCO'], [-1,-1,-1])

    def test_interval_includes_zero_at_boundary(self):
        self.assertEqual(t.definite(3,3), 0)
        self.assertEqual(t.definite(-3,3), 0)
        self.assertEqual(t.definite(-4,3), -1)
        self.assertEqual(t.definite(4,3), 1)
        with self.assertRaises(ValueError):
            t.definite(0,-1)

    def test_two_way_trade_and_shared_endpoint(self):
        data = panel()
        self.assertEqual(t.balance(data, '2025-08'), (-100,-80))
        data['2025-08']['T'] += 5
        self.assertEqual(t.balance(data, '2025-08'), (-100,-80))
        self.assertEqual(t.compare(data, data, '2025-08', 2)['remainder'], [-1,-1])

    def test_opposite_remainders_require_same_other_lines(self):
        old = panel()
        new = deepcopy(old)
        for row in new.values():
            row.update(D=245, B=225)
        result = t.compare(old, new, '2025-08', .5)
        self.assertEqual(result, dict(demand=-1, supply_gap=[-1,1], remainder=[-1,1]))
        for key in t.STOCK | t.FLOW:
            with self.subTest(key=key), self.assertRaises(ValueError):
                edit = deepcopy(new)
                edit['2025-08'][key] += 1
                t.compare(old, edit, '2025-08', .5)

    def test_portable_guards_and_no_extra_fields(self):
        report = t.read(t.PUBLIC)
        t.verify(report)
        for path, value in [(('source',),'bad'), (('overlap','flips','remainder'),2),
                            (('stock','2024-11','CO'),[1]*3), (('stock','2025-08','amount'),1),
                            (('stock','2026-03','RC'),[-1,1,1]), (('revisions','2025-10','supply_gap'),[-1,1])]:
            target = revised = deepcopy(report)
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                t.verify(revised)


if __name__ == '__main__':
    unittest.main()

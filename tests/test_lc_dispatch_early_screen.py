import unittest

from scripts.lc_evidence import dispatch_early_screen as early


class EarlyScreen(unittest.TestCase):
    def test_disclosure_collisions(self):
        d = ['2024-02-21', '2024-03-08 10:22', '2024-03-14', '2024-04-01 11:30']
        self.assertTrue(early.ordered(*d, ['2024-03-04']))
        self.assertFalse(early.ordered(*d, ['2024-03-08 09:14']))
        self.assertFalse(early.ordered(d[0], d[1], '2024-03-08', d[3], []))
        self.assertFalse(early.ordered(d[0], d[1], d[2], '2024-03-14 19:00', []))

    def test_volume_and_interest_required(self):
        days = ['2024-02-%02d'%i for i in range(1,11)]
        bar = dict(o=100, c=101, l=99, h=102, v=3, p=6, s=100)
        data = {'LC2403': {days[-1]: bar}}
        row = dict(day=days[-1], contract='LC2403', close=101, settle=100)
        self.assertTrue(early.active(data, days, '2024-02', row))
        for field in ('p','v'):
            data['LC2403'][days[-1]] = dict(bar, **{field:0})
            self.assertFalse(early.active(data, days, '2024-02', row))

    def test_wrong_contract(self):
        days = ['2024-02-%02d'%i for i in range(1,11)]
        data = {'LC2403': {days[-1]: dict(c=101, s=100, l=99, h=102)}}
        with self.assertRaises(ValueError):
            early.active(data, days, '2024-02', dict(day=days[-1], contract='LC2404'))

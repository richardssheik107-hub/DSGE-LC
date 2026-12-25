"""Calendar and grouping checks requiring no proprietary files."""
import copy
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import live_clock as clock, live_clock_audit as audit, live_clock_gap as gaps
from scripts.lc_evidence.record import read


class InventoryClocks(unittest.TestCase):
    def test_calendar_boundaries(self):
        labels = dict.fromkeys(['2025-01-23', '2025-02-06', '2025-02-13', '2025-02-20', '2025-03-06'])
        for day in ('2025-02-01', '2025-02-06', '2025-02-07', '2025-02-28'):
            self.assertEqual(clock.stamp(labels, day), audit.label_map(labels, day))
        self.assertEqual(clock.stamp(labels, '2025-02-01')['pre'], '')
        same = clock.stamp(labels, '2025-02-06')
        self.assertEqual((same['pre'], same['by'], same['post']), ('', '2025-02-06', '2025-02-13'))
        self.assertEqual(clock.stamp(labels, '2025-02-28')['post'], '')
        with self.assertRaises(ValueError):
            clock.stamp(labels, '2025-04-10')

    def test_unsupported_short_and_singular(self):
        self.assertEqual(clock.estimate([dict(d_pre=None)]*16, 'd_pre', 'pq')['n'], 0)
        self.assertFalse(clock.estimate([dict(d_pre=.5)]*7, 'd_pre', 'pq')['r'])
        obs = [dict(d_end=i, price=1., prod=2., b=i, s=i, lag_b=i, lag_s=i, ds=i, db=i)
               for i in range(16)]
        self.assertFalse(clock.estimate(obs, 'd_end', 'pq')['r'])

    def test_grouping(self):
        rng = np.random.default_rng(366)
        panel = rng.normal(size=(16, len(gaps.COLS)))
        indicator = np.array([i in (0, 4, 8) for i in range(16)])
        data = [dict(zip(gaps.COLS, r, strict=True), event=g) for r, g in zip(panel, indicator)]
        for mode in ['raw', 'pq']:
            v = gaps.decomposition(panel, indicator, mode)
            ref = audit.event_decomposition(data, 'event', mode)
            for item in v:
                for col in ref[item]:
                    self.assertAlmostEqual(v[item][col], ref[item][col])
        changes = gaps.deletion_rows(panel, indicator, 'close', 'test')
        result = gaps.deletion_summary(changes)
        self.assertEqual(result['early']['cases'], 560)
        self.assertEqual(result['early']['no_overlap'], 286)
        self.assertEqual(sum(row['target'] for row in changes), 1)

    def test_same_denom_and_frozen_baseline(self):
        r = read(clock.OUT)
        self.assertTrue(clock.verify(r))
        self.assertTrue(gaps.verify(read(gaps.OUT)))
        self.assertTrue(audit.verify(read(audit.OUT)))
        v = read(clock.split.OUT)
        for quote, price in product(('close', 'settle'), ('spot', 'wind')):
            case = f'10.{price}.{quote}.'
            measured = r['tenth'][case+'pq.all']['d_end']
            self.assertEqual(measured[0], 16)
            for i, leg in enumerate(('b', 's'), 1):
                self.assertAlmostEqual(measured[i], v['main'][case+'real.full']['D_'+leg])
        bad = copy.deepcopy(r)
        bad['main']['pq']['cross']['c']['s'] += .1
        with self.assertRaises(ValueError):
            clock.verify(bad)

    def test_calendar_counterexamples(self):
        base = read(clock.OUT)
        extra = read(gaps.OUT)
        self.assertEqual(base['labels']['10']['flags'], dict(same_day=4, long_gap=4, missed_week=3))
        self.assertEqual(base['stability']['complete_leave']['earlier_larger'], 170)
        for event in gaps.EVENTS:
            self.assertGreater(extra['bands'][event+'.pq.d_end_s.excluded']['low'], 0.)
            for quote in ['close', 'settle']:
                item = extra['tenth'][quote+'.'+event+'.omissions']['d_end']
                self.assertGreater(item['nonnegative'], 0)
                self.assertEqual(item['no_overlap_nonnegative'], 0)
                x = base['tenth'][f'10.spot.{quote}.pq.{event}']['d_end'][2]
                self.assertAlmostEqual(x, item['score'])


if __name__ == '__main__':
    unittest.main()

"""Date conditioning, disclosure selection and permutation tests on artificial quotes."""
from copy import deepcopy
from datetime import date, timedelta
from math import log
import unittest

import numpy as np

from scripts.lc_evidence import wanrun_timing as wr
from scripts.lc_evidence.record import read


class WanrunTiming(unittest.TestCase):
    def test_strict_pre_event_and_repeated_quote_dates(self):
        dates = tuple(date(2022, 5, 1)+timedelta(days=i) for i in range(27))
        prices = tuple(100.+i for i in range(27))
        same_day = wr.quotes((dates, prices), dates[-1])
        self.assertTrue(same_day['quoted'])
        self.assertEqual(same_day['end'], '2022-05-26')
        self.assertAlmostEqual(same_day['r5'], 100*log(125/120))
        self.assertAlmostEqual(same_day['r10'], 100*log(125/115))
        sat, sun = [wr.quotes((dates, prices), date(2022, 5, d)) for d in (28, 29)]
        self.assertEqual(sat, sun)
        self.assertFalse(sat['quoted'])
        self.assertEqual(sat['end'], '2022-05-27')
        with self.assertRaises(ValueError):
            wr.quotes((dates, prices), dates[10])

    def test_contract_threshold_applies_to_each_contract_not_its_daily_sum(self):
        prices = [(date(2021, 12, 1)+timedelta(days=i), 100.+i) for i in range(220)]
        source = [dict(signed='2022/6/21', wan='4700', row=str(k)) for k in range(2)]
        source.append(dict(signed='2022/6/24', wan='5000', row='3'))
        source.append(dict(signed='2022/7/1', wan='8000', row='4'))
        panel = wr.panel(source, prices)
        events = [x for x in panel if x['signed']]
        self.assertEqual([x['n'] for x in events], [2, 1])
        self.assertFalse(wr.eligible(events[0], 'large'))
        self.assertTrue(wr.eligible(events[1], 'large'))
        self.assertFalse(wr.eligible(events[1], 'without_final_events'))
        self.assertTrue(events[1]['final_week'])
        with self.assertRaises(ValueError):
            wr.panel(source, prices + prices[-1:])

    def test_fixed_counts_enumerate_without_replacement(self):
        x = np.array([[1., 4.], [2., 5.], [3., 6.], [4., 7.]])
        y = wr.alternatives(x, 2)
        self.assertEqual(len(y), 6)
        np.testing.assert_allclose(y[:, 0], [-2., -1., 0., 0., 1., 2.])
        np.testing.assert_allclose(y[:, 1], y[:, 0])
        for size in (0, 4):
            with self.assertRaises(ValueError):
                wr.alternatives(x, size)

    def test_event_weights_unsupported_cells_and_delete_month(self):
        data = [dict(month=m, weekday=2, signed=s, r5=q, r10=-q)
                for m, s, q in ((1, True, 10.), (1, True, 14.), (1, False, 3.),
                                (2, True, 0.), (2, False, 3.), (3, True, -100.))]
        result, _, _ = wr.compare(data, 'calendar')
        self.assertEqual(result['unmatched'], 1)
        self.assertEqual(result['events'], 3)
        self.assertEqual(result['assignments'], 6)
        self.assertAlmostEqual(result['horizons']['5']['gap'], 5.)
        self.assertEqual(result['horizons']['5']['omit_month']['1'], -3.)
        self.assertEqual(result['horizons']['5']['omit_month']['2'], 9.)
        self.assertEqual(result['horizons']['5']['exceed'], result['horizons']['10']['exceed'])
        self.assertEqual(result, wr.compare(data, 'calendar')[0])

    def test_published(self):
        v = wr.validate(read(wr.OUT))
        bad = deepcopy(v)
        bad['split']['horizons']['5']['final'] += .1
        with self.assertRaises(ValueError):
            wr.validate(bad)
        bad = deepcopy(v)
        bad['cases']['calendar']['horizons']['5']['exceed'] += 1
        with self.assertRaises(ValueError):
            wr.validate(bad)


if __name__ == '__main__':
    unittest.main()

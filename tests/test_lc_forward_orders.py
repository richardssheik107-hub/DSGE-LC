"""Artificial release calendars, matched holdings and independent summary checks."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import forward_orders as study
from scripts.lc_evidence.record import months, read


def example():
    dates = months('2023-01', '2025-01')
    return [dict(month=m, issue=m+'-06 10:00', release=dates[k+2]+'-06 08:00', target='next',
                 previous=k % 5, lc_plan=k % 4, lfp_previous=k % 7, lfp_plan=k % 8, spot=k % 2,
                 prior_plan=k % 3, miss=k % 7-k % 3, ore=k % 4, spot_old=1., ore_old=2.,
                 complete=True, winter=False, y=k % 12, **study.sc.calendar_features(dates[k+1]))
            for k, m in enumerate(dates[:-2])]


class ForwardOrders(unittest.TestCase):
    def test_cutoff_same_day_and_target_horizon(self):
        rows = example()
        before = study.forecast(rows, 'plan', 'next')[0]
        self.assertEqual(before['trained'], 8)
        self.assertEqual(before['month'], rows[10]['month'])
        self.assertEqual(rows[8]['release'][:10], before['issue'][:10])
        for r in rows[8:]:
            r['y'] += 1200
        for r in rows[11:]:
            r['lfp_plan'] += 400
            r['spot'] -= 900
        new = study.forecast(rows, 'plan', 'next')[0]
        self.assertNotEqual(before['y'], new['y'])
        for k in ('reference', 'augmented', 'training'):
            self.assertEqual(before[k], new[k])

    def test_freeze_and_rolling(self):
        rows = example()
        first = study.forecast(rows, 'published', 'next', 'locked')
        self.assertEqual(len({r['training'] for r in first}), 1)
        self.assertEqual(len(first), study.PLAN['tail'])
        for r in rows[-6:]:
            r['y'] += 100
        second = study.forecast(rows, 'published', 'next', 'locked')
        self.assertEqual([x['augmented'] for x in first], [x['augmented'] for x in second])
        rolled = study.forecast(rows, 'published', 'next', 'rolling')
        self.assertTrue(all(r['trained'] == 8 for r in rolled))

    def test_signal_timing_and_release_gap(self):
        s = {'2024-04':dict(issue='2024-04-10', lfp_plan=12.),
             '2024-05':dict(issue='2024-05-10', lfp_plan=3., sha='v')}
        obs = {'2024-04':dict(month='2024-04', release='2024-05-10', value=5., sha='v')}
        d = study.material_info(s, obs, '2024-05')
        self.assertEqual((d['lfp_plan'], d['miss']), (3., -7.))
        self.assertIsNone(study.material_info(s, {}, '2024-05')['miss'])
        s['2024-04']['issue'] = '2024-05-10'
        with self.assertRaises(ValueError):
            study.material_info(s, obs, '2024-05')

    def test_no_interpolation(self):
        rows = example()
        rows[3]['prior_plan'] = rows[3]['miss'] = None
        rows[4]['lfp_plan'] = None
        self.assertEqual(len(study.available(rows, 'joint', 'next', 'expanding')), len(rows)-2)
        self.assertEqual(len(study.available(rows, 'published', 'next', 'expanding')), len(rows))
        rows[0]['winter'] = True
        self.assertEqual(len(study.available(rows, 'plan', 'next', 'summer')), len(rows)-2)

    def test_publication_day_excluded(self):
        spot = [('2024-02-'+str(k), float(k)) for k in range(10, 21)]
        a, when = study.language.endpoints(spot, '2024-02-14 12:00', 5)[1]
        self.assertEqual(when, '2024-02-15|2024-02-20')
        self.assertAlmostEqual(a, 100*np.log(20/15))
        spot[4] = ('2024-02-14', 1e9)
        self.assertEqual(a, study.language.endpoints(spot, '2024-02-14 08:00', 5)[1][0])

    def test_shift_by_direct_projection(self):
        raw = [dict(x=-1., y=2., lc_plan=4.), dict(x=1., y=9., lc_plan=7.)]
        current = dict(target='now', x=1., lc_plan=6.)
        y, delta = study.fit(raw, current, ['x'], 1.)
        self.assertAlmostEqual(y, 7.)
        self.assertLess(delta, 1e-10)
        # When all predictors are constant only the intercept survives.
        for t in raw:
            t['x'] = 0.
        self.assertAlmostEqual(study.fit(raw, current, ['x'], 1.)[0], 6.)

    def test_omit_and_retrain(self):
        raw = example()
        trial = study.material_test(raw, study.BASE, omit=raw[3]['month'])
        self.assertEqual(len(trial[0]['training'].split('|')), 8)
        self.assertTrue(all(raw[3]['month'] not in r['training'] for r in trial))
        self.assertEqual(trial[0]['month'], raw[11]['month'])

    def test_parse_without_converting_flat_words(self):
        text = '11月的预期有所变化，较10月磷酸铁锂产量继续环增2.8%，同比变化10%'
        self.assertAlmostEqual(study.extra_projection(text, '2024-11'), 2.8)
        with self.assertRaises(ValueError):
            study.extra_projection('11月的预期持平，同比变化30%', '2024-11')
        with self.assertRaises(ValueError):
            study.extra_projection(text+text, '2024-11')

    def test_public_cells_and_timing(self):
        v = study.validate(read(study.OUT))
        self.assertEqual(study.score([{}, {}, {}]), dict(n=3))
        bad = deepcopy(v)
        bad['clock'][0]['quote_end'] = bad['clock'][0]['issue'][:10]
        with self.assertRaises(ValueError):
            study.validate(bad)
        bad = deepcopy(v)
        bad['supplemental']['paired']['targets'].pop()
        with self.assertRaises(ValueError):
            study.validate(bad)
        bad = deepcopy(v)
        bad['supplemental']['split']['next']['plan']['gain'] += 1.
        with self.assertRaises(ValueError):
            study.validate(bad)


if __name__ == '__main__':
    unittest.main()

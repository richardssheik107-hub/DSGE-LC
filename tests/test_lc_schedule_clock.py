"""Artificial chronology checks independent of licensed quote data."""
from copy import deepcopy
import unittest

from scripts.lc_evidence import schedule_clock as study
from scripts.lc_evidence.record import months, read


def sample():
    m = months('2023-01','2024-11')
    data = []
    for i,(v,nxt) in enumerate(zip(m,m[1:])):
        row = dict(month=v,origin=v+'-08 08:00',release=nxt+'-08 08:00',
                   previous=i%5,lag=i%7,signal=2-i%3,low=2-i%3,high=2-i%3,
                   y=i%9,approx=False,expanded=False,spot=.1*i,ore=i%2,
                   year_date='',year_ago=None,**study.calendar_features(v))
        data.append(row)
    return data


class ScheduleClockTests(unittest.TestCase):
    def test_price_endpoints(self):
        rows = [(f'2024-01-{k:02}',k,k+1) for k in range(1,17)]
        a = study.quote_features(rows,'2024-01-13 23:59')
        b = study.quote_features(rows,'2024-01-13 00:00',5)
        self.assertEqual((a['quote_start'],a['quote_end']),('2024-01-07','2024-01-12'))
        self.assertEqual(b['quote_end'],'2024-01-07')
        rows[12] = ('2024-01-13',1e10,0)
        self.assertEqual(study.quote_features(rows,'2024-01-13 23:59'),a)

    def test_lfp_target(self):
        self.assertEqual(study.downstream('1月，中国磷酸铁锂材料产量环比下降约8.2%。预计下月环比增长10%。',
                                          '2024-01'),(-8.2,True))
        with self.assertRaises(ValueError):
            study.downstream('11月，中国磷酸铁锂产量环比上升3%。','2024-01')
        with self.assertRaises(ValueError):
            study.downstream('1月，中国磷酸铁锂产量预计环比上升3%。','2024-01')

    def test_same_day_and_future_labels(self):
        q = sample()
        before = study.forecast('smm_lc',q,'expanding')[0]
        # Train rows 0..7. Row 8 is released on the forecast day for row 9.
        self.assertEqual(before['month'],q[9]['month'])
        self.assertEqual(before['trained'],8)
        for z in q[8:]:
            z['y'] += 200.
        for z in q[10:]:
            z['signal'] += 300.
            z['spot'] += 20000.
        after = study.forecast('smm_lc',q,'expanding')[0]
        self.assertEqual(before['pred'],after['pred'])
        self.assertNotEqual(before['y'],after['y'])

    def test_locked_coefficients_and_rolling(self):
        q = sample()
        locked = study.forecast('smm_lc',q,'locked')
        for i,z in enumerate(q[-study.TAIL:]):
            z['y'] = 2000.+i
        new = study.forecast('smm_lc',q,'locked')
        self.assertEqual([r['pred'] for r in locked],[r['pred'] for r in new])
        self.assertEqual(len(set(r['training'] for r in new)),1)
        rolling = study.forecast('smm_lc',q,'rolling')
        self.assertTrue(all(v['trained']==study.MINIMUM for v in rolling))
        self.assertNotEqual(rolling[0]['training'],rolling[-1]['training'])

    def test_zero_dispersion_and_ridge_scale(self):
        train = [dict(x=-1.,y=-2.,z=1.),dict(x=1.,y=2.,z=1.)]
        self.assertAlmostEqual(study.ridge(train,dict(x=1.,z=999.),['x','z']),1.)
        self.assertAlmostEqual(study.ridge(train,dict(z=999.),['z']),0.)

    def test_portable(self):
        report = study.validate(read(study.OUT))
        self.assertEqual(report['common']['n_strict'],9)
        invalid = deepcopy(report)
        r = invalid['experiments']['steel_lfp']['locked']['training'][0]
        r['last_label'] = r['cutoff']
        with self.assertRaises(ValueError):
            study.validate(invalid)


if __name__=='__main__':
    unittest.main()

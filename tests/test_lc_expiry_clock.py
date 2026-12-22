"""Public tests for a fixed-maturity nearby premium and the two adjacent spot changes."""
import unittest
from copy import deepcopy
from statistics import correlation, stdev

import numpy as np

from scripts.lc_evidence import expiry_clock as ec


def sample():
    months = ['2023-11','2023-12','2024-01','2024-02']
    grid = {m:[m+f'-{i:02d}' for i in range(1,16)] for m in months}
    spot = {d:(j+1)*200+i for j,m in enumerate(months) for i,d in enumerate(grid[m])}
    cpi = {m:(j+1,) for j,m in enumerate(months)}
    pairs,bars = [],{}
    for m,t in zip(months[1:3],months[2:],strict=True):
        k = 'LC'+t
        end = grid[t][9]
        day = grid[m][9]
        for i,d in enumerate(grid[m]):
            bars[k,d] = dict(settlement_flag='in_range',close_price=i+1,settlement_raw=i+3)
        pairs.append(dict(day=day,end=end,contract=k,close=10,settle=12,spot=spot[day],expiry=spot[end]))
    return pairs,spot,bars,grid,cpi,{}


class QuoteDates(unittest.TestCase):
    def test_exact_overlap(self):
        a,b = ec.levels(sample(),'tenth')
        self.assertEqual(a['target'],b['current'])
        self.assertEqual(a['current'],b['previous'])
        self.assertEqual(a['target_dates'],b['close_dates'])
        self.assertNotEqual(a['contract'],b['contract'])

    def test_shift_never_pushes_delivery(self):
        for k,i in [('minus',9),('plus',11),('early',9)]:
            r = ec.levels(sample(),k)[0]
            self.assertEqual(r['current_dates'],f'2023-12-{i:02d}')
            self.assertEqual(r['close'],i)
            expected = '2024-01-09' if k=='early' else '2024-01-10'
            self.assertEqual(r['target_dates'],expected)
            self.assertLessEqual(expected,r['end'])

    def test_windows(self):
        a = ec.levels(sample(),'monthly_spot')[0]
        b = ec.levels(sample(),'monthly')[0]
        t = ec.levels(sample(),'trailing')[0]
        self.assertEqual(a['current'],b['current'])
        self.assertEqual(a['close'],10.)
        self.assertEqual(b['close'],8.)
        self.assertEqual(t['close'],8.)
        self.assertEqual(t['target_dates'].split('|')[-1],t['end'])
        self.assertEqual(len(t['settle_dates'].split('|')),5)

    def test_flag_not_replaced_with_close(self):
        src = sample()
        k = src[0][0]['contract']
        src[2][k,'2023-12-10']['settlement_flag'] = 'zero_missing'
        with self.assertRaises(ValueError):
            ec.levels(src,'tenth')
        a = ec.levels(src,'trailing')[0]
        self.assertEqual(a['settle'],9.5)
        self.assertEqual(a['close'],8.)

    def test_price_base_cpi_timing(self):
        tab = ec.levels(sample(),'tenth')
        a,b,c = [ec.panel(tab,k,'simple','close') for k in ec.PLAN['units']]
        np.testing.assert_allclose(a['premium'],b['premium'])
        self.assertAlmostEqual(1+c['premium'][0],(1+b['premium'][0])*2/3)
        self.assertAlmostEqual(1+a['forward'][0],(1+b['forward'][0])*2/3)
        z = ec.panel(tab,'real','log','close')
        for k,x in a.items():
            np.testing.assert_allclose(z[k],np.log1p(x))

    def test_sd_direction_and_omissions(self):
        x,y = np.array([1.,.2,0.,4.]),np.array([3.,1.,8.,2.])
        r,rows = ec.stats(x,y)
        self.assertAlmostEqual(r['ratio'],stdev(y)/stdev(x))
        self.assertAlmostEqual(r['corr'],correlation(x,y))
        for i,m in enumerate(rows):
            a,b = np.delete(x,i),np.delete(y,i)
            self.assertAlmostEqual(m['corr'],correlation(a,b))
            self.assertAlmostEqual(m['ratio'],stdev(b)/stdev(a))
        with self.assertRaises(ValueError):
            ec.stats(np.ones(4),x)
        with self.assertRaises(ValueError):
            ec.stats(x,x+np.nan)

    def test_calendar_decomposition(self):
        a = dict(premium=np.array([-.1,.2,.3]),forward=np.array([3.,1.,2.]))
        b = dict(premium=a['premium']*3,forward=a['forward']*2)
        pieces = ec.decomposition(a,b)
        rho = correlation(a['premium'],a['forward'])
        self.assertAlmostEqual(sum(pieces.values()),rho)
        self.assertAlmostEqual(pieces['anchor'],rho/6)
        self.assertAlmostEqual(pieces['target'],rho/6)
        self.assertAlmostEqual(pieces['basis'],rho/3)
        self.assertAlmostEqual(pieces['interaction'],rho/3)

    def test_record(self):
        ref = ec.validate(ec.read(ec.OUT))
        bad = deepcopy(ref)
        bad['decomposition']['chain']['monthly']['close']['anchor'] += .1
        with self.assertRaises(ValueError):
            ec.validate(bad)
        bad = deepcopy(ref)
        bad['results']['chain']['tenth']['real']['log']['close']['now']['ratio'] += .01
        with self.assertRaises(ValueError):
            ec.validate(bad)

"""Stock-exit bounds, clocks, daily matching and an independent ledger example."""
from datetime import date
import unittest

import numpy as np

from scripts.lc_evidence import pickup_bridge as pb


def interval(x):
    return np.column_stack([x,x])


class Pickup(unittest.TestCase):
    def setUp(self):
        self.q = np.array([10.,15.,10.,14.,12.,15.])
        self.stock = np.array([4.,2.,5.,6.,8.,4.])

    def test_explicit_cohorts(self):
        for a in (1.,.99):
            actual = pb.lag_columns(self.q,self.stock,a,8)
            expected = np.repeat(self.stock[:,None],9,axis=1)
            for t,row in enumerate(expected):
                for lag in range(9):
                    for j in range(max(t-lag+1,1),t+1):
                        sold = a*self.stock[j-1]+self.q[j]-self.stock[j]
                        row[lag] += a**(t-j)*sold
            np.testing.assert_allclose(actual,expected,rtol=1.e-12)

    def test_fixed_distribution_and_scale(self):
        q,n = self.q,self.stock
        y = pb.lag_columns(q,n,.99,2)@np.array([.7,.2,.1])
        y[:2] += [2.,.8]
        inputs = (interval(q),interval(n),interval(y/1.1),.99)
        err,gap,k = pb.delayed(*inputs,2)
        self.assertLess(max(err,gap),1.e-9)
        self.assertAlmostEqual(k,1.1)
        self.assertGreater(pb.delayed(*inputs,2,fixed=True)[0],1.e-4)
        self.assertGreater(pb.delayed(*inputs,1)[0],1.e-4)

    def test_time_varying_handoff(self):
        a,q,n = .99,self.q,self.stock
        frac = np.array([.1,.4,0.,.15,.3])
        early = q[1:]+a*n[:-1]-n[1:]
        y = n+np.r_[.5,frac*early]
        args = (interval(q),interval(n),interval(y),a)
        ans = pb.varying(*args,fixed=True,cash=n)
        np.testing.assert_allclose(ans['lag'],frac,atol=1.e-10)
        np.testing.assert_allclose(ans['pickup']*q.mean(),q[1:]+a*y[:-1]-y[1:])
        self.assertAlmostEqual(ans['value'],.4)
        self.assertGreater(pb.delayed(*args,1,fixed=True)[0],0.)

    def test_break_in_scale(self):
        q,n = self.q,self.stock
        y = n/np.r_[1.,1.,1.,2.,2.,2.]
        args = (interval(q),interval(n),interval(y),1.,0)
        self.assertGreater(pb.delayed(*args)[0],0.)
        self.assertAlmostEqual(pb.delayed(*args,regimes=[0,0,0,1,1,1])[0],0.)

    def test_calendar_holiday_and_daily(self):
        panel = [dict(month='2024-02',book_volume=29.),dict(month='2024-03',book_volume=31.)]
        end = [pb.end(r['month']) for r in panel]
        self.assertEqual(end[0],date(2024,2,29))
        stock = {date(2024,2,29):6.,date(2024,3,31):6.}
        volumes = {date(2024,2,j):7. for j in (8,15,21,28)}
        stats = pb.calendar(panel,stock,volumes)[-1]
        self.assertEqual(stats['weeks'],2)
        data = pb.calendar(panel,stock,volumes,return_nodes=True,exact=True)
        q,n = interval([29.,31.]),interval([4.,4.])
        args = (data,end,q,n)
        self.assertAlmostEqual(pb.days(*args,2,2)[0],0.)
        self.assertAlmostEqual(pb.days(*args,0,2,peak_rate=True)[0],1.)
        self.assertAlmostEqual(pb.days(*args,0,0)[0],.75/30.)
        with self.assertRaises(ValueError):
            pb.days(*args,3,2)

    def test_fifo_physical_ledger(self):
        stamps = [date(2025,1,31),date(2025,2,5),date(2025,2,28)]
        v = dict(calendar=np.array([1.,2.,2.,1.,2.]),wait=np.array([1.,.5]),
                 stock=np.array([2.,2.]),early=[2.5],pickup=[3.])
        panel = [dict(month=m) for m in ('2025-01','2025-02')]
        ledger,error = pb.replay(panel,stamps,v)
        self.assertAlmostEqual(error,0.)
        self.assertAlmostEqual(ledger[0]['previous_pickup'],1.)
        v['wait'][0] = 1.1
        with self.assertRaises(ValueError):
            pb.replay(panel,stamps,v)

    def test_portable(self):
        v = pb.validate(pb.read(pb.OUT))
        main = v['scenarios'][0]
        self.assertGreater(main['clocks']['calendar']['max_delay_0_to_8'][1],.07)
        self.assertGreater(main['free_breaks'][1]['lower'][1],.04)
        self.assertLess(main['windows'][1]['lower'][0],1.e-8)
        full = v['day_bounds'][0]
        self.assertGreater(full['at_most_13_free'],0.)
        self.assertGreater(full['at_least_14_free'],0.)
        self.assertGreater(full['peak_14_21_31'][0],3.)
        main['clocks']['calendar']['max_delay_0_to_8'][2] = 1.
        with self.assertRaises(ValueError):
            pb.validate(v)


if __name__=='__main__':
    unittest.main()

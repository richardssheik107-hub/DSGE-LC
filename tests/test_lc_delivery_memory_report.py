import unittest
from unittest.mock import patch
import numpy as np
from scripts.lc_evidence import delivery_memory_report as report

s = report.src


class Memory(unittest.TestCase):
    def test_history(self):
        x = np.arange(27)*.10
        y = x.copy()
        shift = [.25,-.125]
        y[[0,23]] += shift[0]
        y[1] += shift[1]
        with patch.object(s.verify,'bounds',return_value=np.array([.25,.125])):
            s.identity(None,x,y,shift)
            for k in (0,23,1,17,18,3):
                z = y.copy()
                z[k] += .000001
                with self.assertRaises((ValueError,AssertionError)):
                    s.identity(None,x,z,shift)

    def test_conditioning(self):
        days = s.DAYS
        signals = {d:[3.,-.5] for d in days}
        sensitivities = {d:(np.array([1.,0.]),np.eye(2)) for d in days}
        with patch.object(s.verify,'bounds',return_value=np.array([1.,2.])):
            rows = s.support.subset(None,signals,sensitivities)
            self.assertEqual(s.support.summary(rows)['separated'],22)
            for r in rows.values():
                self.assertEqual(r['response']['nearest']['control'],[1.,-.5])
            del rows[days[0]]
            with self.assertRaises(ValueError):
                s.support.summary(rows)

    def test_missing_market_and_inconsistent_ledger(self):
        market = dict(targets=22,common_months=None,arms=None,contrasts=None,conditioning_fit=None)
        def check(row,n):
            report.coverage(row,n,report.score,'conditioning_fit')
        check(market,0)
        check(market,159)
        for row,n in (({},0),(dict(market,common_months=22),0),(market,160),
                      (dict(market,arms={}),0),(dict(market,common_months=22),175)):
            with self.assertRaises(ValueError):
                check(row,n)

    def test_release(self):
        audit = dict(attempts=176,accepted=175,branches=175*18720,retries=0,
                     max_raw=1e-10,max_scaled=1e-10,max_initial=1e-12)
        row = dict(audit=audit,market={},tangent=dict(targets=22,reachable=0,gray=5,separated=17,
                   rank_two=22,plan_outside=0,basis_outside=5,on_tangent_face=10))
        obj = dict(id=560,sha256_lf={},groups={f'i{i}_{m}':row for i,m in s.old.h.r.keys()})
        with patch.object(report,'check_hashes'), patch.object(report,'coverage'):
            report.portable(obj)
            row['tangent']['rank_two'] = 400
            with self.assertRaises(ValueError):
                report.portable(obj)
            row['tangent']['rank_two'] = 22
            audit['max_raw'] = 1e-6
            with self.assertRaises(ValueError):
                report.portable(obj)
            audit['max_raw'] = 0.
            row['tangent']['gray'] = 0
            with self.assertRaises(ValueError):
                report.portable(obj)

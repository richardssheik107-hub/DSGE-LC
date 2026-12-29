import unittest
import tempfile
from pathlib import Path

import numpy as np

from scripts.lc_evidence import dispatch_pool_report as report


fit = report.fit


def ledger():
    posts = {}
    for d in fit.DAYS:
        for k in range(8):
            checks = [dict(passed=True,sign=i,limit=1.e-10,branches=9360,failed={},bad={},
                           minima={'room':.001},maxima={'raw':1.e-10}) for i in (2*k+1,2*k)]
            posts[d,k] = dict(input={'date':d,'pair':k},achieved=1.,passed=True,checks=checks)
    return posts


class Pilot(unittest.TestCase):
    def test_both_signs(self):
        rows = ledger()
        self.assertEqual(report.validate_set(rows)['edges'],748800)
        rows[fit.FIRST]['checks'][1]['sign'] += 1
        with self.assertRaises(ValueError):
            report.validate_set(rows)

    def test_bad_shadow(self):
        rows = ledger()
        rows[fit.FIRST]['checks'][0]['maxima']['order'] = 1.01e-8
        with self.assertRaises(ValueError):
            report.validate_set(rows)

    def test_reject_partial_success(self):
        rows = ledger()
        rows[fit.FIRST]['passed'] = False
        self.assertEqual(report.validate_set(rows)['accepted'],39)
        del rows[fit.FIRST]
        with self.assertRaises(ValueError):
            report.validate_set(rows)

    def test_fixed_step(self):
        x,h = 0.,1.
        for k in range(6):
            x,h = fit.next_step(x,h,False)
            self.assertEqual(x,0.)
            self.assertEqual(h,2.**(-k-1))
        self.assertEqual(h,fit.MIN)
        self.assertLess(fit.next_step(x,h,False)[1],fit.MIN)
        self.assertEqual(fit.next_step(.75,.25,True),(1.,0.))
        self.assertEqual(fit.next_step(.5,.125,True),(.625,.25))

    def test_column_identity(self):
        self.assertEqual(len(report.C),len(report.COLS))
        self.assertEqual(report.COLS[:4],report.score.MARKET)
        self.assertNotEqual(report.C['premium'],report.C['basis_level'])
        self.assertNotEqual(report.C['spot'],report.C['spot_level'])
        self.assertEqual(sum(report.score.SIZES),768)

    def test_round_trip(self):
        x = [np.zeros((8**j,27)) for j in range(5)]
        v = [np.zeros((8**j,32)) for j in range(5)]
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder)/'trial.npz'
            sha = fit.archive(a,x,v)
            xx,vv = fit.read_policy(a,sha)
            for before,after in zip(x+v,xx+vv,strict=True):
                np.testing.assert_array_equal(before,after)
            with self.assertRaises(ValueError):
                fit.read_policy(a,'0'*64)
            with self.assertRaises(FileExistsError):
                fit.archive(a,x,v)

    def test_positive_limit(self):
        rows = ledger()
        rows[fit.FIRST]['checks'][0]['minima']['room'] = 0.
        with self.assertRaises(ValueError):
            report.validate_set(rows)


if __name__=='__main__':
    unittest.main()

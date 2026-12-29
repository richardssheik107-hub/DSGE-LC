"""Independent identities for #743, with no commercial files."""
import unittest

import numpy as np
from scripts.lc_evidence import dispatch_legacy_calendar as stress
from tests.test_lc_dispatch_legacy_goods import panel,printed


class LegacyClock(unittest.TestCase):
    def test_natural_time(self):
        for m1,m2,d in [('2026-03','2026-04',[31/28,30/28]),('2024-03','2024-04',[31/29,30/29]),
                        ('2026-01','2026-02',[1.,28/31])]:
            np.testing.assert_array_equal(stress.calendar(m1,m2),d)
        with self.assertRaises(ValueError):
            stress.calendar('2025-03','2025-05')

    def test_endpoints(self):
        x=panel()
        box=printed(.48,.45)
        mid,lo,hi=box
        for measured in (False,True):
            lower,frac=stress.lower(x,box,measured)
            values=[]
            for y in np.where((np.arange(64)[:,None] >> np.arange(6))%2,lo,hi):
                p,a,s0,s1,b,s2=y
                op=s0/p if measured else .5
                d1=(s1-s0+.01*a)/p
                d2=(s2-s1+.01*b)/p
                gate=(a+b)/p-d1-d2-.01*(2*op+d1)
                values.append(gate-2*.995-.99*(op-.2))
            np.testing.assert_allclose(lower,min(values),atol=1.e-12)
            np.testing.assert_allclose(frac,min(values)/1.99,atol=1.e-12)

    def test_survey_adjustment_changes_only_free_opening(self):
        x=panel()
        obs=printed(.47,.44)
        for advance in (False,True):
            lhs,coef=stress.condition(x,advance,True)
            for row in obs:
                p=row[2]/row[0]
                amended={k:v.copy() for k,v in x.items()}
                for field in ('prev_free','prev_physical'):
                    amended[field][:,0]+=p-.5
                expected,right=stress.prior.constraints(amended,advance,False)
                np.testing.assert_array_equal(lhs,expected)
                np.testing.assert_allclose(coef@row,right@row,atol=1.e-12)

    def test_same_month_units(self):
        x=panel(64)
        x['gate']=x['flex']+x['picked']
        results=stress.window(x,printed(.5,.5),(np.ones(2)))
        for key in ('model','survey'):
            for case in stress.CASES:
                self.assertEqual(results[case+'_'+key],results['monthly_'+key])
                self.assertEqual(results[case+'_'+key]['center'],1.)

    def test_cannot_shrink_gross_below_inherited_contract(self):
        x=panel(64)
        x['gate']=x['flex']+x['picked']
        with self.assertRaises(ValueError):
            stress.window(x,printed(.5,.5),np.array([.1,.1]))

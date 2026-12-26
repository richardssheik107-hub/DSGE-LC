"""Synthetic post hoc inventory diagnostics without any signed tree files."""
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import delivery_storage_pressure as p


def case(rush=0.,availability=2.,fresh=.1):
    rule = p.old.Rule(survival=1.,share=.5,linear=.1,convex=.2,adjustment=2.,
                      beta=.9,gamma=1.,output=1.)
    anchor = p.old.Anchor(spot=2.,urgency=0.,stock=1.)
    J = np.array([1.])
    n = np.array([[.3,.3]])
    i = np.array([.8])
    today = rush*np.maximum(.5*(availability-i-J),0.)
    later = rush*np.maximum(.5*(2.-n-i[:,None]),0.)
    # Make G(.8,.3)=0. The implication for G(1,1) need not match G(1,.3).
    current = dict(inv=i,spot=1.04+.5*today+.45*later[:,0],U=today,producer_c=J,
                   available=availability*J,fee=4.*J,fresh=fresh*J,toll_fresh=.2*fresh*J)
    ones = np.ones_like(n)
    future = dict(inv=n,spot=2.*ones,U=later,producer_c=ones,available=2.*ones,
                  fee=4.*ones,fresh=.1*ones,toll_fresh=.02*ones)
    return rule,anchor,rush,J,current,future,np.array([.5,.5])


class StoragePressureTests(unittest.TestCase):
    def test_no_change_with_different_continuations_can_reverse_the_sign(self):
        v,f,e = p.diagnose(*case())
        self.assertAlmostEqual(v['delta'][0],-.2)
        self.assertAlmostEqual(v['fixed_next'][0]*2.,.8)
        self.assertAlmostEqual(v['flat'][0]*2.,-.46)
        self.assertAlmostEqual(v['flat_fixed_urgency'][0],v['flat'][0])
        self.assertFalse(f['flat_physical_failure'][0])
        self.assertLess(e['right_flat'][0],1.e-12)

    def test_stock_group_is_not_invariant_and_remainder_is_retained(self):
        v,_,e = p.diagnose(*case())
        self.assertAlmostEqual(v['grouped'][0],1.8*(.3-1.)/4.)
        self.assertAlmostEqual(v['mechanical'][0],1.8*(-.2)/4.)
        self.assertAlmostEqual(v['moved'][0],1.8*(.3-.8)/2.2)
        self.assertAlmostEqual(v['moved'][0]+v['remainder'][0],v['delta'][0])
        self.assertLess(e['group'][0],1.e-13)
        self.assertNotAlmostEqual(v['prior_equation_error'][0],0.)

    def test_urgency_kink_and_physical_screen_are_visible(self):
        values,flags,errors = p.diagnose(*case(rush=1.1,availability=2.,fresh=2.1))
        self.assertTrue(flags['crossing'][0])
        self.assertTrue(flags['flat_physical_failure'][0])
        self.assertNotAlmostEqual(values['flat'][0],values['flat_fixed_urgency'][0])
        self.assertLess(errors['right_fixed_next'][0],1.e-12)
        self.assertLess(errors['right_flat'][0],1.e-12)
        self.assertGreater(errors['wide_flat'][0],1.e-8)

    def test_group_weighting_and_raw_counts_have_distinct_denominators(self):
        first = p.combine([p.diagnose(*case())])
        second = p.combine([p.diagnose(*case(rush=2.))]*8)
        self.assertEqual(first['counts']['flat_positive'],0)
        self.assertEqual(second['counts']['flat_positive'],8)
        summary = p.summarize([first,second])
        self.assertEqual(summary['nodes'],9)
        self.assertEqual(summary['node_counts']['flat_positive'],8)
        self.assertEqual(summary['equal_group_rates']['flat_positive'],.5)
        self.assertEqual(summary['positive_groups']['flat'],1)

    def test_reserved_cohort_does_not_read_archive(self):
        with self.assertRaisesRegex(ValueError,'reserved #495'):
            p.run(Path('missing'),Path('missing'),Path('missing'),495)


if __name__=='__main__':
    unittest.main()

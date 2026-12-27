"""Public fixtures for post-solve accounting, sign conventions and selection."""
import unittest
import numpy as np
from scripts.lc_evidence import dispatch_split as s, dispatch_depth as depth


class SplitTest(unittest.TestCase):
    def test_zero_and_cancellation(self):
        self.assertIsNone(s.projections([1.,2.],[-1.,-2.])['level'])
        p = s.projections([2.,4.],[-1.,-2.])
        self.assertEqual(p['variation'],2.)
        self.assertEqual(p['level'],2.)
        self.assertIsNone(s.projections([2.,1.],[0.,1.])['variation'])

    def test_mean_and_centered_differ(self):
        p = s.projections([1.,1.,1.],[-1.,0.,1.])
        self.assertAlmostEqual(p['level'],.6)
        self.assertEqual(p['variation'],0.)
        self.assertEqual(p['bias'],[1.,1.,0.])

    def fixture(self):
        # Survey builds, first model row builds but becomes a draw after replacing Q.
        y = [[1.,.1,.9]]*22
        groups = list(range(21))+[0]
        def row(out,change):
            return dict(output=out,gate=out-change,physical=change,observed=change,
                        loss=0.,held=0.,toll_change=0.,log_total=change,log_own=change)
        f = [row(1.5,.2),row(1.1,-.2),row(.5,-.1),row(1.,5.e-11)]+[row(1.,0.) for _ in range(18)]
        return y,f,groups

    def test_actual_build_must_be_a_model_draw_before_substitution(self):
        y,f,g = self.fixture()
        n = s.arm(y,f,False,g)
        self.assertEqual(n['normalized_build'],1)
        self.assertEqual(n['miss'],2)
        self.assertEqual(n['fixed_output_still_draw'],1)
        self.assertEqual(n['draw'],dict(n=0))

    def test_title_mapping_includes_both_categories(self):
        y,f,g = self.fixture()
        f[0].update(held=.21,toll_change=.03,observed=-.04,log_own=-.04)
        self.assertEqual(s.arm(y,f,True,g)['miss'],3)
        with self.assertRaises(AssertionError):
            s.arm(y,f,False,g)

    def test_fixed_policy_switch_can_reverse_direction(self):
        y,f,g = self.fixture()
        f[0].update(log_own=-.05)
        after = [dict(r) for r in f]
        after[0].update(log_total=-.1)
        o = s.ownership(y,f,after)
        self.assertEqual(o['measurement_first']['switch'],1)
        self.assertEqual(o['measurement_after']['switch'],0)
        self.assertEqual(o['reopen_first']['switch'],1)
        self.assertEqual(o['reopen_after']['switch'],0)

    def test_incomplete_denominator(self):
        y,f,g = self.fixture()
        with self.assertRaises(ValueError):
            s.arm(y,f[:-1],False,g)

    def test_depth_uses_coverage_and_not_scores(self):
        c = {str(i):i+1 for i in range(22)}
        c['16'] = c['21']
        flags = {str(i):i<6 for i in range(22)}
        chosen = depth.selected(c,flags)
        self.assertEqual(len(chosen),7)
        self.assertIn('16',chosen)
        self.assertNotIn('21',chosen)
        with self.assertRaises(ValueError):
            depth.selected(dict(c,extra=1.),flags)

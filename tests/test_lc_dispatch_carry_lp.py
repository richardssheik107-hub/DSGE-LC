"""Synthetic carry rows, including singular closed endpoints."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_carry_lp as lp


def point(active, small, gap):
    q, s = (1.5 if active else .5), 1.
    free = .125 if small else .5
    p = 1.+gap-.25*free+2.*max(q-s+.125, 0.)
    return dict(qlo=q, qhi=q, slo=s, shi=s, plo=p, phi=p, floor=s-free,
                cap=.5, offset=-1., slope=.25, rush=2., shift=.125, gtol=.0625, itol=.125)


class CarryLP(unittest.TestCase):
    def test_each_face_can_be_the_only_witness(self):
        for active in (False, True):
            for small in (False, True):
                with self.subTest(active=active, small=small):
                    row = point(active, small, .75 if small else .0625)
                    with patch.object(lp, 'linprog', wraps=lp.linprog) as run:
                        self.assertIs(lp.verify(row), True)
                        self.assertEqual(run.call_count, 4)
                        for call in run.call_args_list:
                            options = call.kwargs['options']
                            self.assertEqual(options['primal_feasibility_tolerance'], 1.e-10)
                            self.assertEqual(options['dual_feasibility_tolerance'], 1.e-10)

    def test_lower_gap_applies_even_at_low_inventory(self):
        for active in (False, True):
            for small in (False, True):
                self.assertIs(lp.verify(point(active, small, -.0625)), True)
                self.assertIs(lp.verify(point(active, small, -.0625001)), False)
            self.assertIs(lp.verify(point(active, False, .0625001)), False)
            self.assertIs(lp.verify(point(active, True, .0625001)), True)

    def test_kink_with_zero_inventory_and_tolerances(self):
        row = dict(point(False, True, 0.), qlo=1., qhi=1., shift=0., floor=1.,
                   itol=0., gtol=0., plo=1.5, phi=1.5, cap=0.)
        self.assertTrue(lp.verify(row))
        self.assertFalse(lp.verify(dict(row, floor=.99)))
        self.assertFalse(lp.verify(dict(row, cap=-.01)))
        self.assertTrue(lp.verify(dict(row, plo=1., phi=1.)))

    def test_multiple_price_and_quantity_choices_needed(self):
        # q >= 1.5 from the capacity constraint. With g=0 and q >= 1.5
        # the price must reach at least the submitted upper endpoint.
        row = dict(point(True, False, 0.), qlo=1., qhi=2., cap=-.5, gtol=0., plo=0.)
        self.assertTrue(lp.verify(row))
        self.assertFalse(lp.verify(dict(row, phi=row['phi']-.001)))
        self.assertFalse(lp.verify(dict(row, qhi=1.499)))
        self.assertTrue(lp.verify(dict(row, slo=.75, shi=1.25)))

    def test_inverted_closed_intervals_rejected_before_solver(self):
        row = point(True, True, .5)
        with patch.object(lp, 'linprog', side_effect=AssertionError('LP received inverted bounds')):
            for key in ('q', 's', 'p'):
                bad = dict(row)
                bad[key+'lo'] = np.nextafter(bad[key+'hi'], np.inf)
                self.assertIs(lp.verify(bad), False)
            self.assertIs(lp.verify(dict(row, floor=np.nextafter(row['shi'], np.inf))), False)

    def test_input_and_unverified_solver_results_never_pass(self):
        row = point(False, True, 0.)
        for bad in ({}, dict(row, phi=np.nan), dict(row, cap=[.2]), dict(row, floor=1j),
                    dict(row, itol=-.1), dict(row, gtol=-.1)):
            with self.assertRaises(ValueError):
                lp.verify(bad)
        for result in (SimpleNamespace(status=4, x=None), SimpleNamespace(status=0, x=np.zeros(6))):
            with patch.object(lp, 'linprog', return_value=result), self.assertRaises(ValueError):
                lp.verify(row)

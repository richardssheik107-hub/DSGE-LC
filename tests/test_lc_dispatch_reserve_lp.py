"""Synthetic #679 minimum-reserve witnesses in original quantity units."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_reserve_lp as lp


def case(**changes):
    row = dict(qlo=2., qhi=2., slo=1.5, shi=1.5, plo=1., phi=1., floor=.5,
               cap=.5, offset=-1., slope=1., rush=1., shift=-.125,
               gtol=.125, itol=.125, batch=.5, ceiling=None, maximum=1.)
    return dict(row, **changes)


class ReserveLP(unittest.TestCase):
    def test_rush_uses_output_less_total_stock_with_no_extra_x(self):
        # Free stock = 1-x. Rush = .375, so g=.625-x. The upper
        # gap limit first holds at x=.5, where the rush face is active.
        self.assertEqual(lp.minimum(case()), .5)
        self.assertIsNone(lp.minimum(case(maximum=.49999)))
        self.assertEqual(lp.minimum(case(maximum=.5)), .5)
        self.assertEqual(lp.minimum(case(shift=-.5)), .875)
        self.assertEqual(lp.minimum(case(shift=-.75)), .875)

    def test_least_solution_among_distinct_active_and_inactive_optima(self):
        # At q <= 1.5 only x >= .875 works. Allowing q=2 relaxes this
        # to x >= .375. The first feasible face does not give the minimum.
        row = case(qlo=1., shift=0.)
        with patch.object(lp, 'linprog', wraps=lp.linprog) as run:
            self.assertEqual(lp.minimum(row), .375)
            self.assertEqual(run.call_count, 4)
            for call in run.call_args_list:
                options = call.kwargs['options']
                self.assertEqual(options['primal_feasibility_tolerance'], 1.e-10)
                self.assertEqual(options['dual_feasibility_tolerance'], 1.e-10)
        self.assertEqual(lp.minimum(dict(row, qhi=1.5)), .875)

    def test_ceiling_rises_by_half_but_manufacture_by_the_entire_amount(self):
        row = case(slope=0., rush=0., batch=1.25, maximum=.75)
        self.assertEqual(lp.minimum(row), 0.)
        row['ceiling'] = 1.625
        self.assertEqual(lp.minimum(row), .75)
        self.assertIsNone(lp.minimum(dict(row, batch=1.25001)))
        self.assertIsNone(lp.minimum(dict(row, ceiling=1.62499)))
        self.assertIsNone(lp.minimum(dict(row, floor=.751)))
        self.assertIsNone(lp.minimum(dict(row, cap=-.51)))

    def test_low_inventory_permits_positive_gap_but_never_negative_violation(self):
        for shift in (-1., 0.):
            row = case(slope=0., rush=0., shift=shift, offset=0., itol=.25)
            self.assertEqual(lp.minimum(row), .75)
            self.assertEqual(lp.minimum(dict(row, itol=0.)), 1.)
            self.assertEqual(lp.minimum(dict(row, offset=-1.125, maximum=0.)), 0.)
            self.assertIsNone(lp.minimum(dict(row, offset=-1.126)))

    def test_zero_maximum_nests_carry_if_static_restrictions_are_slack(self):
        for shift in (-.75, -.5, -.125, .25, .5, .75):
            row = case(shift=shift, maximum=0.)
            expected = 0. if lp.carry.verify(row) else None
            self.assertEqual(lp.minimum(row), expected)

    def test_reversed_bounds_and_negative_maximum_are_empty(self):
        with patch.object(lp, 'linprog', side_effect=AssertionError('Inverted LP bounds')):
            for row in (case(maximum=-1.e-15), case(qlo=np.nextafter(2., 3.)),
                        case(shi=1.49), case(phi=.99), case(floor=1.51),
                        case(batch=2.01), case(batch=.75, ceiling=.74)):
                self.assertIsNone(lp.minimum(row))

    def test_invalid_inputs_solver_status_and_bad_witness_are_rejected(self):
        for row in ({}, case(maximum=None), case(ceiling=np.inf), case(shift=np.nan),
                    case(batch=[.5]), case(shift=2j), case(gtol=-.1), case(itol=-.1)):
            with self.assertRaises(ValueError):
                lp.minimum(row)
        for result in (SimpleNamespace(status=4, x=None),
                       SimpleNamespace(status=0, x=np.zeros(6), fun=0.)):
            with patch.object(lp, 'linprog', return_value=result), self.assertRaises(ValueError):
                lp.minimum(case())

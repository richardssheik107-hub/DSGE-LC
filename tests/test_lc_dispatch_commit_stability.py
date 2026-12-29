"""Offline #801 checks. Synthetic gates never invoke the direction search."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_commit_stability as audit


def candidate(old=False, inside=False, funded=False):
    return dict(old=old, strict=inside, inside=inside, funded=funded)


def panel():
    return dict(inside=True, distance=1.e-7, post=dict(
        valid=True, strict=True, inner=.1, market=dict(sign=True, distance=.009),
        physical=1.e-12, g=0., H=0., price=0., tight=1.e-5))


class Stability(TestCase):
    def test_same_address_can_have_two_distinct_origins(self):
        pair = {'A':candidate(old=True), 'B':candidate(inside=True)}
        values = audit.row(pair, False)
        self.assertEqual(values, [1,1,0,1,1,0,1,0,0,0,0,0])
        audit.validate_row(values, [1,1,1,0,1,1,0,0,0])
        pair['A'] = candidate(old=True, inside=True, funded=True)
        self.assertEqual(audit.row(pair, True)[10], 1)

    def test_lost_strict_is_not_reclassified_as_an_exclusion(self):
        values = audit.row({'A':candidate(old=True)}, False)
        self.assertEqual(values[8:], [1,0,0,1])
        audit.validate_row(values, [1,1,1,0,1,1,0,0,0])
        values[-1] = 0
        with self.assertRaises(ValueError):
            audit.validate_row(values, [1,1,1,0,1,1,0,0,0])

    def test_no_change_to_reserve_and_no_rounding_up_the_cap(self):
        x = np.r_[np.zeros(33),1.]
        y = x.copy()
        y[31] = audit.run.STEP
        self.assertEqual(audit.displacement(x, y, y[31]), audit.run.STEP)
        y[31] = np.nextafter(y[31], np.inf)
        with self.assertRaises(ValueError):
            audit.displacement(x, y, y[31])
        y[31] = 0.
        y[32] = 1.e-13
        with self.assertRaises(ValueError):
            audit.displacement(x, y, 1.e-13)

    def test_strict_edge_and_original_valuation_gate(self):
        a = panel()
        a['post']['price'] = audit.run.T
        self.assertFalse(audit.failures(a, 1.e-8, 1.e-8, 1., 0.))
        a.update(inside=False, distance=audit.run.T)
        self.assertEqual(audit.failures(a, 1.e-8, 1.e-8, 1., 0.), {'guard'})
        a = panel()
        a['inside'] = a['post']['strict'] = False
        a['post']['price'] = np.nextafter(audit.run.T, np.inf)
        self.assertEqual(audit.failures(a, 1.e-8, 1.e-8, 1., 0.), {'valuation'})

    def test_retain_joint_carry_and_stack_violations(self):
        a = panel()
        a['inside'] = a['post']['strict'] = False
        a['post'].update(g=8.e-9, physical=3.e-9)
        self.assertEqual(audit.failures(a, 5.e-9, 1.e-8, 1., 0.), {'carry','outer'})

    def test_public_artifact_and_inconsistent_overlap(self):
        with patch.object(audit.run,'single',side_effect=AssertionError('no search')):
            report = audit.read(audit.PUBLIC)
            audit.verify(report)
            corrupt = deepcopy(report)
            corrupt['solver']['B']['inside'] -= 1
            with self.assertRaises(ValueError):
                audit.verify(corrupt)

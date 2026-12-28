"""#689 synthetic handoff to the unchanged #607 suffix, without solving."""
from contextlib import contextmanager
from types import MethodType
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import (dispatch_contingent_prefix as prefix,
                                dispatch_contingent_problem as model,
                                dispatch_contingent_suffix as suffix, live_quota)
from tests.test_lc_dispatch_roll_root import case


@contextmanager
def tree(j, arm):
    with case('both', 2) as (t, states, controls, _):
        t.__class__ = live_quota.Quota
        t.mode, t.volume, t.unit, t.adjust = 'near', 2., .25, 1.
        t.unconstrained = MethodType(live_quota.Quota.equations, t)
        x, v = states[:2], controls[:2]
        for i in range(1, 4):
            x.append(t.move(x[i], t.allocation(x[i], v[i])).reshape(-1, 27))
            v.append(np.repeat(v[i], 8, axis=0))
        problem = model.Contingent(t, x, v, j, arm)
        problem.seed[j-1][:, 32] = .001
        X, V = problem.init(4, problem.seed)
        early, _, counts, lower = prefix.audit(problem, X, V)
        yield problem, X, V, lower, counts, early


class SuffixTests(unittest.TestCase):
    def test_menu_realized_before_first_suffix_decision(self):
        for j, arm in ((1, 'demand'), (2, 'material')):
            with self.subTest(j=j), tree(j, arm) as (problem, x, v, lower, counts, early):
                self.assertLess(early['transition'], 1.e-11)
                self.assertGreater(np.ptp(x[j][:8, 17]), .001*problem.m.qref)
                saved = [a.copy() for a in (*x, *v, lower)]
                maximum, minimum, late = suffix.audit(problem, x, v, lower)
                self.assertEqual(late['roots'], counts['leaves'])
                self.assertEqual(late['edges']+counts['edges'], 32*585)
                self.assertEqual(late['signed_parents'], 2*((4096-8**j)//7))
                self.assertEqual(late['terminal_nodes'], 4*4096)
                for name in ('initial', 'menu_allocation', 'transition', 'fold_raw',
                             'fold_scaled', 'leaf_match', 'stock_link', 'pair'):
                    self.assertLess(maximum[name], 1.e-11, name)
                self.assertGreater(maximum['raw'], 1.e-8)  # No fitted controls.
                self.assertIn('collateral', minimum)
                self.assertIn('debt_W', minimum)
                for a, b in zip((*x, *v, lower), saved, strict=True):
                    np.testing.assert_array_equal(a, b)

    def test_wrong_signed_plan_and_terminal_transfer_are_recorded(self):
        with tree(2, 'material') as (p, x, v, lower, _, _):
            lower[-1, 17] += .002
            x[-1][-1, 18] += .004
            maximum, _, counts = suffix.audit(p, x, v, lower)
            self.assertAlmostEqual(maximum['initial'], .002)
            self.assertGreaterEqual(maximum['transition'], .00399)
            self.assertAlmostEqual(maximum['stock_link'], .004)
            self.assertEqual(counts['terminal_nodes'], 16384)

    def test_no_option_columns_or_menu_after_handoff(self):
        with tree(1, 'demand') as (p, x, v, lower, _, _):
            extra = np.column_stack((v[1], np.zeros(8)))
            for controls, low in (([v[0], extra, *v[2:]], lower), (v, lower[:-1])):
                with self.assertRaises(ValueError):
                    suffix.audit(p, x, controls, low)
            original = p.allocation
            def altered(a, b):
                return dict(original(a, b), menu=np.zeros(len(a)))
            with patch.object(p, 'allocation', altered), self.assertRaisesRegex(ValueError, 'Original target'):
                suffix.audit(p, x, v, lower)


if __name__ == '__main__':
    unittest.main()

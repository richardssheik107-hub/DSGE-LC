"""Small signed #692 blocks. No archived controls or tree correction."""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import (dispatch_edge_finance as edge, dispatch_model,
                                dispatch_terminal_parallel as projection)
from tests.test_lc_dispatch_defer_problem import factory


class EdgeFinanceTests(TestCase):
    def setUp(self):
        t = self.t = factory()
        self.enterContext(dispatch_model.installed(t, 'both'))
        self.enterContext(projection.terminal(t))
        x = self.x = np.tile(t.s, (3, 1))
        v = self.v = t.start(x)
        z = t.allocation(x, v)
        # On opposite sides of the old W floor but within its numerical band.
        room = z['next_bonds'][:2, 0]-t.m.p.debt_floors[0]
        x[:2, 11] += z['bond_price'][:2]*(np.array([-1.e-10, 1.e-10])-room)
        self.y = t.move(x, t.allocation(x, v)).reshape(-1, 27)
        self.w = t.start(self.y)

    def panel(self):
        return edge._panel(self.t, self.x, self.v, self.y, self.w)

    def test_financier_signs_equivalent_consumption_and_strict_sources(self):
        self.w[:8, 10] += np.linspace(.45, .7, 8)
        self.w[16:, 10] -= .8
        self.w[:, 9] -= 1.2  # D's unprojected gap must not lead W/I/F.
        with patch.object(edge, 'BATCH', 2):
            r = self.panel()
        json.dumps(r, allow_nan=False)
        self.assertEqual(r['nodes'], 3)
        self.assertEqual(r['leader'], ['F'])
        self.assertGreater(r['peaks']['D'], r['peaks']['F'])
        self.assertEqual((r['f_over'], r['f_positive'], r['f_negative']), (2, 1, 1))
        self.assertEqual((r['old_bound'], r['w_nonpositive'], r['overlap']), (2, 1, 1))
        self.assertEqual((r['f_bound'], r['f_nonpositive_w']), (1, 1))
        self.assertEqual(r['strict_sources']['debt_W'], 1)
        self.assertNotIn('debt_D', r['strict_sources'])
        self.assertEqual(r['f_direction'], -1)
        z = self.t.allocation(self.x, self.v)
        c = self.t.allocation(self.y, self.w)['consumption'].reshape(3, 8, 4)
        p = self.t.m.p
        ratio = z['consumption'][:, 3]*(c[:, :, 3]**-p.gamma[3]).mean(1)**(1./p.gamma[3])
        expected = z['bond_price']-p.beta*ratio**p.gamma[3]
        self.assertAlmostEqual(r['f_ratio'], ratio[2])
        self.assertAlmostEqual(r['f_peak_signed'], expected[2])
        self.assertAlmostEqual(r['peaks']['F'], -expected[2])
        for key in ('transition', 'parent_controls', 'child_controls', 'ratio', 'bond_rows',
                    'd_projected', 'parent_budget_W', 'parent_budget_I', 'child_clearing'):
            self.assertLess(r['checks'][key], 1.e-12, key)
        # Unsolved guesses can violate F's cash account. Keep the observation.
        self.assertGreater(r['checks']['child_budget_F'], 1.e-4)

    def test_positive_financier_gap_and_another_owner_leading(self):
        self.w[:8, 10] += .7
        self.w[:, 7] -= 1.5
        r = self.panel()
        self.assertEqual(r['leader'], ['W'])
        self.assertEqual(r['f_direction'], 1)
        self.assertEqual(r['f_negative'], 0)
        self.assertLess(r['f_ratio'], 1.)

    def test_reject_bad_edge_but_do_not_turn_equation_errors_into_selection(self):
        with self.assertRaisesRegex(ValueError, 'Complete six-step'):
            edge.diagnose(self.t, [self.x, self.y], [self.v, self.w])
        self.y[-1, 11] += .001
        with self.assertRaisesRegex(ValueError, 'handoff'):
            self.panel()

    def test_row_mismatch_is_not_a_financial_diagnosis(self):
        original = self.t.equations
        def damaged(*args):
            rows = original(*args)
            rows[:, 9] += .001
            return rows
        with patch.object(self.t, 'equations', damaged), self.assertRaisesRegex(ValueError, 'bond rows'):
            self.panel()

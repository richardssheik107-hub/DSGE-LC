"""Synthetic checks of #537. No access to #532 solutions or series."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import delivery_history_resources as check
from tests.test_lc_delivery_prior_resource import artificial


class KnownParentTests(unittest.TestCase):
    def test_initial_branch_can_fail_while_union_passes_and_vice_versa_for_history(self):
        t, x, u = artificial()
        for c, history, correct, reason in (
                (.1, 'compatible', 'contradicted', 'resource_shortfall'),
                (-1., 'contradicted', 'compatible', 'necessary_only')):
            u[:, 10] = c
            r = check.rev.reconstruct(t, x, u)
            prod = check.prior.production.independent(t, x, u, r)
            out = check.prior.independent(t, x, u, r)
            self.assertEqual((out['status'], out['history_status']), ('compatible', history))
            self.assertEqual(check.select(r, prod, out), (correct, reason))

    def test_exclusion_in_a_required_prerequisite_is_not_a_skip(self):
        skipped = dict(status='ineligible', reason='production_prerequisite', branches={})
        prod = dict(status='contradicted', reason='toll_width')
        accepted = dict(status='compatible')
        self.assertEqual(check.select(accepted, prod, skipped), ('contradicted', 'production_toll_width'))
        near = dict(status='ambiguous', reason='near_start')
        self.assertEqual(check.select(near, prod, skipped), ('ambiguous', 'reverse_near_start'))

    def test_gate_withholds_at_boundaries_and_keeps_small_positive_slack_unresolved(self):
        s = np.ones(27)
        floors = np.full(3, -.5)
        self.assertIsNone(check.gate(s, floors, 1.))
        for j, floor in ((8, 0.), (18, 0.), (11, -.5), (12, -.5), (13, -.5)):
            tmp = s.copy()
            tmp[j] = floor
            self.assertEqual(check.gate(tmp, floors, 1.)[0], 'ineligible')
            tmp[j] += .5*check.EPS
            self.assertEqual(check.gate(tmp, floors, 1.)[0], 'ambiguous')
        self.assertEqual(check.gate(s, floors, 0.), ('ineligible', 'collateral_boundary'))

    def test_downstream_floor_preserves_inequality(self):
        p = SimpleNamespace(beta=.99, gamma=(1.,)*4)
        c, later = np.ones(4), np.ones((16, 4))
        c[2] = .5
        self.assertEqual(max(check.euler(p, c, later, .99, 0.).values()), 0.)
        self.assertGreater(check.euler(p, c, later, .99, 1.)['debt_D'], .4)
        c[2], c[3] = 1.2, .8
        g = check.euler(p, c, later, .99, 0.)
        self.assertGreater(min(g.values()), .1)
        with self.assertRaises(ValueError):
            check.euler(p, c, later[1::2], .99, 0.)

    def test_target_uses_earned_output_and_end_custody(self):
        p = SimpleNamespace(inventory_survival=.8)
        m = SimpleNamespace(c0=SimpleNamespace(q=4.), loss=.8, p=p, late=.25, e=.4)
        old = np.zeros(27)
        old[5], old[18], old[19] = 2., 1., 1.
        # Different inherited order and due. End H=.75+.4*(.75*1+.25*2)/.8
        h = 1.375
        z = dict(q=[2.], inv=[.75], c=[1.], physical=[h], ds=[.8+.4+2.-1.-h])
        for label, den in [('level', 4.), ('ratio', 2.)]:
            gaps = check.measurement(m, old, z, h/den, label)
            self.assertLess(max(gaps.values()), 1e-14)
            with self.assertRaises(ValueError):
                check.measurement(m, old, z, .75/den, label)
        with self.assertRaises(ValueError):
            check.measurement(m, old, z, h/4., 'ratio')
        old[18] = -1.
        with self.assertRaises(ValueError):
            check.measurement(m, old, z, h/2., 'ratio')

    def test_activity_and_adjustment_bill_uses_previous_plan_and_ramp(self):
        p = SimpleNamespace(ramp_weights=(.5, .75), adjustment_q=3.)
        m = SimpleNamespace(p=p, shares=np.array([.2, .5, .3]), cscale=2., chi=4., eta=2., k=5.)
        old, state = np.zeros(27), np.zeros(27)
        old[6], old[9], old[10] = 1., 3., 2.
        old[4], old[17], old[20:23] = 1., .5, 1.
        state[4], state[20:23] = 2., 2.
        self.assertAlmostEqual(check.bill(m, old, state), 1.+.5+1.5+2.5*1.5**2)

    def test_partial_tree_never_certifies_a_parent(self):
        with self.assertRaises(ValueError):
            check.inspect(None, [np.zeros((1, 27))], [np.zeros((1, 32))], {'amount': 1.}, 'ratio')

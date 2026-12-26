"""Small independent restrictions on an unobserved parent of the signed roots.

The original-equation audit checks a parent and successor feasibility.
None of these synthetic examples claims a solved continuation policy.
"""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from model.dsge.parameters import Parameters
from model.dsge.residuals import evaluate
from model.dsge.shocks import kernel
from model.dsge.state import Branch, next_state
from model.dsge.steady_state import solve_anchor
from scripts.lc_evidence import delivery_closure as closure
from scripts.lc_evidence import delivery_parent_optimum as parent


def worker_bounds(p, discount, face, child_consumption):
    """E35 gives a ceiling, including when the worker's new debt binds."""
    gamma = p.gamma[0]
    moment = np.mean(np.asarray(child_consumption) ** -gamma)
    ceiling = (discount / (p.beta * moment)) ** (1. / gamma)
    funds = discount * face - p.debt_floors[0]
    # Payroll > labor_share * (worker consumption + all other real uses).
    # Substitute the ceiling only after moving worker consumption to the RHS.
    residual = ((1. - p.labor_share) * ceiling + funds) / p.labor_share
    return ceiling, ceiling + funds, residual


class PredecessorCounterexamples(unittest.TestCase):
    def test_small_projected_error_does_not_certify_an_interior_price(self):
        quote = np.ones(1)
        values = np.array([[1.01, 1., .99]])
        at_limit = np.array([[1., 0., -1.]])
        interior = (1. - 5.e-11) * at_limit
        projected = closure.quota.projected(interior, quote, values, 1., 1.)
        _, checks = parent.risk.intervals(interior, values, quote, 1., 1.)
        self.assertLess(np.max(abs(projected)), closure.K['internal'])
        self.assertLess(checks['regret'], closure.K['internal'])
        # Both nonzero holdings still have room in the profitable direction.
        premium = values[0] - quote[0]
        gap = parent.price_gap(interior[0], premium, 1.)
        np.testing.assert_allclose(gap, [.01, 0., .01], atol=1.e-14)
        self.assertGreater(max(gap), parent.EPS)
        # Exact faces permit these same premia, but reject the reversed signs.
        self.assertEqual(max(parent.price_gap(at_limit[0], premium, 1.)), 0.)
        self.assertGreater(max(parent.price_gap(at_limit[0], -premium, 1.)), parent.EPS)

    def test_binding_collateral_supports_a_nonzero_financial_premium(self):
        anchor = solve_anchor()
        p, x, z = anchor['configured_parameters'], anchor['state'], anchor['choice']
        face, multiplier = z.next_bonds[3], .1
        position = p.beta * face / (p.collateral_bar * z.spot)
        now = replace(z, positions=np.array([-position, 0., position]),
                      collateral_multiplier=multiplier)
        # Settle at +/- half the bond face. F's SDF is beta times .7 or 1.1.
        # All other owners keep the same expected prices and discount factors.
        branches = []
        for weight, eps in kernel(p):
            sign = np.sign(eps[0])
            spot = z.forward + sign * .5 * face / position
            c = z.consumption.copy()
            c[3] /= (.9 + sign * .2) ** (1. / p.gamma[3])
            future = replace(z, spot=spot, consumption=c)
            branches.append(Branch(weight, eps, next_state(x, now, eps, p), future))
        audit = evaluate(x, now, branches, p)
        self.assertTrue(audit['passed'], audit['max_abs_residual'])
        self.assertEqual(audit['branch_count'], 16)
        self.assertAlmostEqual(audit['diagnostics']['collateral_slack'], 0.)
        future_spot = np.array([b.choice.spot for b in branches])
        consumption = np.array([b.choice.consumption for b in branches])
        values, wedge, sdf = parent.risk.pricing(
            p, dict(forward=np.array([z.forward]), consumption=z.consumption[None, :]),
            dict(spot=future_spot, consumption=consumption))
        self.assertAlmostEqual(wedge[0, 2], multiplier * p.collateral_bar * z.spot)
        self.assertAlmostEqual(p.beta, sdf[0, :, 2].sum() + multiplier * p.beta)
        wealth = face + position * (future_spot - z.forward)
        self.assertGreater(np.min(wealth - consumption[:, 3]), 0.)
        free_gap = parent.price_gap(now.positions, values[0] - z.forward, None)
        np.testing.assert_allclose(free_gap, [0., 0., face / (9. * position)], atol=1.e-14)
        self.assertGreater(free_gap[2], parent.EPS)

    def test_four_conditional_equations_cannot_detect_worker_infeasibility(self):
        p = Parameters()
        tree = SimpleNamespace(mode='free', m=SimpleNamespace(p=p, positive_anchor=np.ones(24)))
        state = np.array([0., 0., 1., 1.])
        controls = np.zeros((8, 32))
        controls[:, 7] = np.log(.25)
        np.testing.assert_allclose(closure.reduced(tree, state, controls), 0., atol=1.e-14)
        face = -.05
        self.assertGreater(face, p.debt_floors[0])
        c, payroll, other = worker_bounds(p, .99, face, np.full(16, .25))
        # Fix predecessor omega only for this example. CES and E34 alone
        # force a higher payroll than the worker's previous assets allow.
        wage_floor = p.a0 * (1. - p.omega_bar) ** (1. / (p.epsilon - 1.))
        labor_floor = (wage_floor / (p.labor_weight * c ** p.gamma[0])) ** (
            1. / p.labor_elasticity_power)
        self.assertAlmostEqual(payroll, .7005)
        self.assertAlmostEqual(wage_floor * labor_floor, 1.60655625)
        self.assertGreater(wage_floor * labor_floor, payroll)
        # Even without knowing omega, interior I and D would consume two
        # units at q=beta. This exceeds the residual under nonnegative costs.
        self.assertLess(other, 2.)

    def test_resource_ceiling_keeps_checked_anchors(self):
        for elasticity in (.75, 1.5):
            with self.subTest(elasticity=elasticity):
                anchor = solve_anchor(Parameters(epsilon=elasticity))
                self.assertTrue(anchor['audit']['passed'])
                p, z = anchor['parameters'], anchor['choice']
                c, payroll, other = worker_bounds(
                    p, 1. / z.gross_rate, z.next_bonds[0], np.full(16, z.consumption[0]))
                self.assertAlmostEqual(c, z.consumption[0])
                self.assertLess(z.wage * z.labor_w, payroll)
                self.assertLess(z.output - c, other)

    def test_binding_worker_is_feasible_below_the_euler_ceiling(self):
        anchor = solve_anchor()
        p, x, z = anchor['configured_parameters'], anchor['state'], anchor['choice']
        # W issues face to F. Shift inherited wealth by its discounted value
        # to leave current consumption, wages and the four budgets unchanged.
        size = z.next_bonds[0] - p.debt_floors[0]
        shift = np.array([-size, 0., 0., size])
        state = replace(x, bonds=x.bonds + p.beta * shift)
        eta = p.beta * (1. - 1.1 ** -p.gamma[0])
        now = replace(z, next_bonds=z.next_bonds + shift,
                      debt_multipliers=np.array([eta, 0., 0.]))
        future = replace(z, consumption=z.consumption * [1.1, 1., 1., 1.])
        branches = [Branch(w, e, next_state(state, now, e, p), future) for w, e in kernel(p)]
        audit = evaluate(state, now, branches, p)
        self.assertTrue(audit['passed'], audit['max_abs_residual'])
        self.assertAlmostEqual(now.next_bonds[0], p.debt_floors[0])
        self.assertGreater(eta, 0.)
        c, payroll, other = worker_bounds(
            p, p.beta, now.next_bonds[0], [b.choice.consumption[0] for b in branches])
        self.assertLess(now.consumption[0], c)
        self.assertLess(now.wage * now.labor_w, payroll)
        self.assertLess(now.output - now.consumption[0], other)


if __name__ == '__main__':
    unittest.main()

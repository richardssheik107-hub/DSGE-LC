"""Independent controls for deterministic producer support and engineering scope."""

from dataclasses import replace
from fractions import Fraction as F
from math import cos, sqrt
import unittest

import numpy as np

from model.dsge.economy import budgets
from model.dsge.parameters import Parameters
from model.dsge.state import effective_capacity, state_vector
from model.dsge.steady_state import solve_anchor
from scripts.lc_evidence import site_verify as site
from scripts.lc_evidence import site_verify_producer as pr
from scripts.lc_evidence import site_verify_proof as proof
from scripts.lc_evidence.record import read


class ProducerSupportTests(unittest.TestCase):
    def test_rebuild_matched_original_and_zero_lag_limits(self):
        for lag, g in [(1, ()), (2, (.6,)), (3, (.45, .8)), (12, ()), (17, (.2, .5, .8))]:
            p = replace(Parameters(), construction_lag=lag, ramp_weights=g)
            old = solve_anchor(p)
            a = pr.recalculate(p, "equal_margin")
            self.assertAlmostEqual(a.c.investment, old["choice"].investment, delta=1e-12)
            self.assertAlmostEqual(a.c.wm, old["choice"].wm, delta=1e-12)
            np.testing.assert_allclose(a.c.wb, old["choice"].wb, atol=1e-12, rtol=0.)
            self.assertGreater(a.shadow_min, 0)
            self.assertLess(abs(budgets(a.state, a.c, a.p)[1]), 1e-12)
            if lag <= 2:
                b = pr.recalculate(p, "even_work")
                self.assertAlmostEqual(a.c.investment, b.c.investment, delta=1e-12)
                direction, info = pr.pulses(b, "equal_margin")
                np.testing.assert_equal(direction, 0.)
                self.assertEqual(info["benefit"], 0.)

    def test_one_step_off_steady_inventory_hedge_and_debt(self):
        for rule in pr.RULES:
            cert = pr.recalculate(replace(Parameters(), construction_lag=16), rule)
            p, ref = cert.p, cert.c
            s = cert.state
            # This is an individual budget calculation. Other households do
            # not reoptimize or clear asset, labor or commodity markets here.
            state = replace(s, q_prev=.98*s.q_prev, mature=.97*s.mature,
                            construction=s.construction*np.linspace(.84, 1.13, 15),
                            ramp=s.ramp*.93, inventory_prev=.001,
                            bonds=s.bonds.copy(), old_positions=np.array([1., 0., 0.]))
            state.bonds[1] += .002
            c = pr.copy_choice(ref, q=.93*s.q_prev, investment=1.12*ref.investment,
                               inventory=.002, positions=np.array([-.45, 0., 0.]))
            c.consumption[1] *= .95
            c.next_bonds[1] -= pr.producer_budget(p, rule, state, c)/p.beta
            self.assertGreater(min(pr.slacks(p, state, c)), 0.)
            self.assertAlmostEqual(pr.producer_budget(p, rule, state, c), 0., delta=1e-14)
            yes = cert.wealth(state)+cert.constant - cert.remainder(state, c)
            rhs = c.consumption[1]+p.beta*cert.wealth(pr.next_month(p, state, c))
            self.assertAlmostEqual(yes, rhs, delta=1e-14)
            self.assertGreater(cert.remainder(state, c), .00001)
            # If the forward ceases to match the fixed spot, the omitted
            # settlement term is nonzero and this certificate cannot be used.
            changed = replace(state, old_forward=ref.spot+.01)
            self.assertAlmostEqual(pr.producer_budget(p, rule, changed, c), .01, delta=1e-14)

    def test_short_horizon_sign_reversal(self):
        for rule in pr.RULES:
            c = pr.recalculate(replace(Parameters(), construction_lag=12), rule)
            result = pr.permanent(c)
            gain = result["utility_prefix"]
            self.assertGreater(gain, 0.)
            self.assertLess(result["all_continuations_upper"], 0.)
            self.assertAlmostEqual(gain+result["future_upper"], result["all_continuations_upper"],
                                   delta=1e-13)
            self.assertGreater(result["c_floor"], 0.)
            self.assertGreater(result["capacity_floor"], 0.)

    def test_crossed_rule_cannot_keep_original_anchor(self):
        p = replace(Parameters(), construction_lag=17)
        for rule, other in [pr.RULES, pr.RULES[::-1]]:
            a = pr.recalculate(p, rule)
            j, x = a.c.investment, sum(a.state.construction)
            self.assertAlmostEqual(pr.service(p, rule, j, x), pr.service(p, other, j, x))
            shift, stats = pr.pulses(a, other)
            self.assertEqual(len(np.flatnonzero(shift)), 2)
            self.assertEqual(shift[0] > 0, rule == "equal_margin")
            cross = pr.return_path(a, other, shift, stats["benefit"])
            opposite = pr.return_path(a, other, -shift, -3*stats["benefit"])
            proper = pr.return_path(a, rule, shift, stats["own_loss"])
            self.assertGreater(cross["scaled_utility"], 0.)
            self.assertLess(opposite["scaled_utility"], 0.)
            self.assertLess(proper["scaled_utility"], 0.)
            self.assertAlmostEqual(opposite["pv"], -3*cross["pv"], delta=1e-13)

    def test_original_e07_budget_if_even_work_anchor_is_reused(self):
        # Actual original E33, with the same production and bond path as
        # under equal_margin and the fee difference paid in own consumption.
        cert = pr.recalculate(replace(Parameters(), construction_lag=12), "even_work")
        p, state, c = cert.p, cert.state, cert.c
        self.assertAlmostEqual(budgets(state, c, p)[1], 0., delta=1e-13)
        m = p.construction_lag-1
        shift, stats = pr.pulses(cert, "equal_margin")
        gain = 0.
        for t, delta in enumerate(shift):
            x, j = sum(state.construction), c.investment+delta
            choice = pr.copy_choice(c, investment=j, q=cert.utilization*effective_capacity(state, p))
            gap = pr.producer_budget(p, "equal_margin", state, choice)
            if t < len(shift)-1:
                choice.next_bonds[1] -= gap/p.beta
            else:
                choice.consumption[1] -= gap
            choice.consumption[1] += p.congestion*(m*j-x)**2/(4*m)
            self.assertGreaterEqual(choice.consumption[1], c.consumption[1])
            self.assertAlmostEqual(budgets(state, choice, p)[1], 0., delta=1e-13)
            self.assertGreater(min(pr.slacks(p, state, choice)), 0.)
            gain += p.beta**t * (choice.consumption[1]-c.consumption[1])
            state = pr.next_month(p, state, choice)
        np.testing.assert_allclose(state_vector(state), state_vector(cert.state), atol=1e-12, rtol=0.)
        self.assertGreater(gain, stats["benefit"])


class ProofTests(unittest.TestCase):
    def test_exact_symbol_and_independent_cosines(self):
        bounds = proof.original_bounds()
        self.assertEqual(bounds["bounds"][2]["exact"], "177/2000")
        self.assertLess(F(bounds["lag8_symbol"]), 0)
        p = Parameters()
        for lag in range(1, 9):
            values = proof._symbol(lag, F("0.99"), F("0.20"), F("0.05"))
            for theta in [0., .126, .6, 2., 3.14]:
                x = sqrt(p.beta)*cos(theta)
                direct = p.chi_j+2*p.congestion*sum(
                    p.beta**(k/2)*cos(k*theta) for k in range(1, lag))
                self.assertAlmostEqual(sum(a*x**i for i, a in enumerate(values)), direct,
                                       delta=1e-13)
                if lag <= 7:
                    self.assertGreaterEqual(direct, bounds["bounds"][lag-1]["lower"])
        self.assertEqual(proof.bernstein([F(1), F(-2), F(1)], F(0), F(1)), [1, 0, 0])

    def test_minimax_interior_and_endpoint(self):
        self.assertEqual(proof.minimax([F(1), F(0)], [F(0), F(1)], [F(0), F(0)]),
                         (F(1, 2), F(1, 2)))
        self.assertEqual(proof.minimax([F(80)], [F(60)], [F(20)]), (40, 0))

    def test_progress_witness_requires_short_late_line(self):
        days = [4, 10, 16, 22]
        y = list(map(F, [20, 41, 85, 100]))
        for rule, early, late in [("equal_margin", 3, 14), ("even_work", -2, 13)]:
            first = proof.profile(early, 10, rule, days)
            second = proof.profile(late, 17, rule, days)
            error, w = proof.minimax(first, second, y)
            self.assertEqual((error, w), (F(1, 3), F(61, 150)))
            self.assertGreater(error, F(5, 1000))
            self.assertLess(error, F(1, 2))
            self.assertEqual(proof.profile(16, 17, rule, days), [0, 0, 0, 100])
        support = [("", a, b) for a in range(10, 13) for b in range(13, 18)]
        bound = proof.no_integer_match(days, support, y)
        self.assertEqual(bound["late_line_max_lag"], 6)
        self.assertEqual(bound["remaining_months_needed_if_L2_at_least_ten"],
                         {"all": {"even_work": 2, "equal_margin": 3},
                          "half": {"even_work": 3, "equal_margin": 6}})

    def test_public_record_is_consistent(self):
        a = read(site.REPORT)
        site.verify(a)
        self.assertEqual(len(a["filings_verified"]), 4)
        self.assertEqual(a["project"], proof.project()[0])
        self.assertEqual(len(a["local_sha256"]), 4)


if __name__ == "__main__":
    unittest.main()

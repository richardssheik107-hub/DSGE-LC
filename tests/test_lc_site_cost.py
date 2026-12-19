"""5A deterministic controls. No private data, old policy or estimated input."""
from dataclasses import replace
import unittest

import numpy as np

from model.dsge.economy import budgets, diagnostics
from model.dsge.parameters import Parameters
from model.dsge.steady_state import solve_anchor
from scripts.lc_evidence import gestation, site_cost as site


class SiteCostTests(unittest.TestCase):
    def test_bundle_of_inputs_and_derivatives(self):
        for lag in (1, 2, 10, 17):
            p = replace(Parameters(), construction_lag=lag)
            j, x, h = .019, .025*(lag-1), 1e-6
            for rule in site.RULES[1:]:
                a, b = site.shares(lag, rule)
                self.assertAlmostEqual(a+(lag-1)*b, 1.)
                f = lambda j, x: site.extra(p, rule, j, x)[0]
                value, dj, db = site.extra(p, rule, j, x)
                self.assertAlmostEqual(dj, (f(j+h, x)-f(j-h, x))/(2*h), delta=1e-11)
                if lag > 1:
                    self.assertAlmostEqual(db, (f(j, x+h)-f(j, x-h))/(2*h), delta=1e-11)
                else:
                    self.assertEqual(value, 0.)
                if rule == "equal_margin" and lag > 1:
                    difference = value - p.congestion*j*x
                    self.assertAlmostEqual(difference, p.congestion*((lag-1)*j-x)**2/(4*(lag-1)))

    def test_off_anchor_accounting(self):
        for rule in site.RULES[1:]:
            p, state, base, _ = site.stationary(replace(Parameters(), construction_lag=12), rule)
            old = diagnostics(state, base, p)["real_costs"]["construction"]
            state.construction[0] *= .8
            c = replace(base, investment=1.2*base.investment, consumption=base.consumption.copy())
            j, x = c.investment, sum(state.construction)
            new = p.pj_bar*j + p.chi_j/2*j*j + site.extra(p, rule, j, x)[0]
            delta = new - diagnostics(state, c, p)["real_costs"]["construction"]
            self.assertGreater(abs(delta), 1e-8)
            c.consumption[1] -= new - old
            self.assertAlmostEqual(budgets(state, c, p)[1]+delta, 0., delta=1e-12)
            resources = diagnostics(state, c, p)["final_resource_residual"]
            self.assertAlmostEqual(resources-delta, 0., delta=1e-12)

    def test_original_reproduction_and_terminal_recovery(self):
        for lag, ramp in ((1, ()), (3, (.45, .8)), (17, ()), (12, (.2, .3, .95))):
            conf = replace(Parameters(), construction_lag=lag, ramp_weights=ramp)
            old = solve_anchor(conf)
            p0, s0, c0 = old["parameters"], old["state"], old["choice"]
            for rule in site.RULES:
                p, s, c, results = site.stationary(conf, rule)
                self.assertLess(results["residual"], 1e-11)
                if rule != "even_work" or lag == 1:
                    self.assertAlmostEqual(c.investment, c0.investment, delta=1e-12)
                    np.testing.assert_allclose(c.wb, c0.wb, atol=1e-12, rtol=0.)
                else:
                    self.assertGreater(results["original_residual_here"], 1e-8)
                for n, f in site.DESIGN:
                    d = site.deviation(p, s, c, rule, n, f)
                    self.assertLess(d["gain_error"], 2e-13)
                    self.assertLess(d["max_E33"], 1e-12)
                    self.assertLess(d["max_terminal"], 1e-12)
                    if rule != "E07":
                        self.assertGreaterEqual(d["curvature"], p.chi_j)
                        self.assertLess(max(d["gain_plus"], d["gain_minus"]), 0.)
                if rule == "E07":
                    d = site.deviation(p, s, c, rule, 96, .01)
                    reference = gestation.deviations(p0, s0, c0, gestation.direction(p0)[0], d["curvature"])
                    for sign in ("plus", "minus"):
                        self.assertAlmostEqual(d["gain_"+sign], reference["pv_gain_"+sign], delta=2e-13)
                    self.assertEqual(d["gain_plus"] > 0, lag > 3)

    def test_joint_perturbations_and_return(self):
        for lag, ramp in ((1, ()), (17, (.2, .4, .6, .9))):
            conf = replace(Parameters(), construction_lag=lag, ramp_weights=ramp)
            for rule in site.RULES:
                p, s, c, _ = site.stationary(conf, rule)
                for sign in (1, -1):
                    result = site.joint(p, s, c, rule, sign)
                    self.assertLess(result["identity_error"], 2e-13)
                    self.assertGreater(min(result[k] for k in ("own", "utilization", "carry", "adjustment")), 0.)
                    if rule != "E07":
                        self.assertLess(result["gain"], -result["own"])

    def test_progress_is_a_conditional_outer_bound(self):
        data = site.read(site.audit("project_case"))
        pairs = list(site.compare_progress(data, range(10, 18)))
        self.assertEqual(len(pairs), 16)
        dec21 = [r for r in pairs if r["month"] == "2021-12"]
        self.assertEqual(len(dec21), 4)
        self.assertAlmostEqual(min(r["lower_pct"] for r in dec21), 100*9/16)
        self.assertTrue(all(r["observed_pct"] == 41 and r["gap_pp"] >= 15.25 for r in dec21))
        self.assertTrue(all(r["gap_pp"] < 1e-10 for r in pairs if r["month"] == "2022-12"))

    def test_scenario_support(self):
        scenarios = list(site.scenarios())
        self.assertEqual(len(scenarios), 545)
        for name in ("early", "linear", "late"):
            cases = [(a, p) for a, p in scenarios if a["ramp"] == name]
            self.assertEqual(len(cases), 180)
            self.assertEqual({p.construction_lag for _, p in cases}, set(range(10, 18)))
            self.assertEqual(sum(not a["extra_month"] for a, _ in cases), 148)
            self.assertTrue(all(p.depreciation > 0 for _, p in cases))


if __name__ == "__main__":
    unittest.main()

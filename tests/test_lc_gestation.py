"""Portable independent checks for E07 at longer construction lags."""

import unittest
from dataclasses import replace

import numpy as np

from model.dsge.parameters import Parameters
from model.dsge.steady_state import solve_anchor
from scripts.lc_evidence import gestation as g


class GestationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info, cls.rows = g.run()

    def test_event_calendar_and_exit(self):
        # Independent coding of the evidence window. One extra month is
        # reported only for newly admitted (line, L, R) combinations.
        dates = set()
        for lag in range(10, 18):
            line = ("first" if lag <= 12 else "second_profile_quarters"
                    if lag <= 15 else "second_installation_then_trial")
            first_age = 16-lag if lag <= 12 else 0
            for r in range(first_age, 21-lag):
                dates.add((line, lag, r, int(lag+r > 19)))
        self.assertEqual(sum(extra == 0 for _, _, _, extra in dates), 37)
        self.assertEqual(len(dates), 45)
        expected = {(*entry, d) for entry in dates for d in (0.03, 1/60, 1/120, 1/384)}
        actual = {(x["line"], x["L"], x["R"], x["extra_month"], x["delta"]) for x in self.rows[1:]}
        self.assertEqual(actual, expected)
        self.assertEqual(len(self.rows), len(expected)+1)

    def test_finite_witness_and_originals(self):
        self.assertLess(self.info["max_raw"], 1e-8)
        self.assertLess(self.info["max_budget"], 1e-12)
        self.assertLess(self.info["max_terminal"], 1e-12)
        self.assertGreater(self.info["min_debt_slack"], 0.)
        self.assertGreater(self.info["min_gain"], 10000*self.info["max_gain_error"])
        for idx, row in enumerate(self.rows):
            self.assertGreater(row["capacity_slack"], 0)
            self.assertLess(row["utilization"], row["util_upper"])
            self.assertLess(row["util_upper"], 1.)
            self.assertLessEqual(row["net_curvature"], row["upper_all_g"])
            self.assertEqual(row["upper_all_g"] < 0, idx > 0)
            for sign in ("plus", "minus"):
                self.assertAlmostEqual(row["pv_gain_"+sign], row["predicted_gain"], delta=2e-13)
                self.assertEqual(row["pv_gain_"+sign] > 0, idx > 0)

    def test_symbol_and_matrix(self):
        p = Parameters()
        self.assertAlmostEqual(self.info["benchmark_e07_lower"], 0.0885, places=13)
        times = np.arange(g.N)
        distance = abs(times[:, None]-times[None, :])
        for lag in range(1, 18):
            floor = self.info["e07_spectrum_minimum"][str(lag)]
            self.assertEqual(floor < 0, lag >= 8)
            # A dense trigonometric grid independently checks the polynomial roots.
            theta = np.linspace(0., np.pi, 50001)
            symbol = p.chi_j + sum(2*p.congestion*p.beta**(h/2)*np.cos(h*theta)
                                   for h in range(1, lag))
            self.assertAlmostEqual(float(np.min(symbol)), floor, delta=1e-7)
            dj, curvature = g.direction(replace(p, construction_lag=lag))
            x = dj*p.beta**(times/2)
            hessian = np.where(distance == 0, p.chi_j,
                               (distance < lag)*p.congestion*p.beta**(distance/2))
            self.assertAlmostEqual(float(x @ hessian @ x), curvature, places=12)
            self.assertGreaterEqual(float(np.linalg.eigvalsh(hessian)[0]), floor-1e-12)

    def test_profiles_and_boundary_lags(self):
        for lag, weights in ((1, ()), (10, (0.00001,)*9), (10, (0.99999,)*9),
                             (12, (0.1, 0.1, 0.9, 0.9)), (17, ())):
            p = replace(Parameters(), construction_lag=lag, ramp_weights=weights)
            row = g.inspect(p)
            self.assertLessEqual(row["net_curvature"], row["upper_all_g"])
            self.assertEqual(row["net_curvature"] < 0, lag > 1)
            self.assertAlmostEqual(row["J"]*row["service"], row["K"], places=11)

    def test_independent_cash_flows(self):
        # Direct present values from cohort services and trailing starts.
        # No call to budgets, deviations, adjustment or next_state in this replay.
        p = replace(Parameters(), construction_lag=10, ramp_weights=(0.05, 0.10, 0.2, 0.3, 0.4, 0.6))
        anchor = solve_anchor(p)
        choice, state = anchor["choice"], anchor["state"]
        k0 = state.mature + np.dot(p.ramp_weights, state.ramp)
        dj, _ = g.direction(p)
        n = g.N + p.construction_lag + p.ramp_length + 24
        dates = np.arange(n)
        age = dates[:, None]-np.arange(g.N)[None, :]
        past = (age > 0) & (age < p.construction_lag)
        unit = np.zeros((n, g.N))
        for index in range(n-p.construction_lag):
            weight = p.ramp_weights[index] if index < p.ramp_length else 1.
            unit[age == index + p.construction_lag] = (1-p.depreciation)**index*weight

        def receipts(amount):
            impulse = amount*choice.investment*dj/max(abs(dj))
            j = choice.investment + np.pad(impulse, (0, n-g.N))
            backlog = choice.investment*(p.construction_lag-1) + past @ impulse
            k = k0 + unit @ impulse
            q = choice.q*k/k0
            np.testing.assert_allclose(k[-24:], k0, atol=1e-13, rtol=0)
            margin = choice.spot - choice.wage/p.al - p.m_bar
            return (margin*q - p.alpha_q/(1+p.nu_q)*q**(1+p.nu_q)/k**p.nu_q
                    - p.adjustment_q/2*np.diff(q, prepend=choice.q)**2
                    - p.pj_bar*j - p.chi_j/2*j*j - p.congestion*j*backlog)

        original = receipts(0.)
        estimate = g.inspect(p)
        for scale in (1., -1., 0.5, -0.5):
            gain = float(p.beta**dates @ (receipts(scale*g.FRACTION)-original))
            self.assertGreater(gain, 0.)
            self.assertAlmostEqual(gain, estimate["predicted_gain"]*scale**2, delta=1e-13)


if __name__ == "__main__":
    unittest.main()

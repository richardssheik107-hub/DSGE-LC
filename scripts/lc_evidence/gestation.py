"""Test E07/E16 stationary candidates with a finite producer deviation.

Uses public timing scenarios for each Yongxing line separately. Prices are taken
as given by the individual. No market-clearing requirement is imposed on a
unilateral deviation. No stochastic policy is reused or selected here.
"""

import json
from dataclasses import replace
from functools import lru_cache
from math import sqrt

import numpy as np
from numpy.polynomial import Chebyshev
from scipy.optimize import brentq

from model.dsge.economy import budgets
from model.dsge.parameters import Parameters
from model.dsge.state import effective_capacity, next_state, state_vector
from model.dsge.steady_state import solve_anchor

from .buildout import EXIT, clocks
from .project_case import timings
from .record import HERE, ROOT, VERIFY, audit, close, read, require

FILES = [
    HERE / "gestation.py", HERE / "buildout.py", HERE / "project_case.py",
    HERE / "buildout_scope.json", HERE / "capacity_scope.json", audit("project_case"),
    VERIFY / "lc_evidence_buildout_20261217.json", ROOT / "docs/06_equation_chain.md",
    ROOT / "references/lc_evidence_yongxing_20261216.json",
    *(ROOT / "model/dsge" / f"{name}.py" for name in
      ("economy", "state", "shocks", "parameters", "residuals", "steady_state")),
]
N = 96
FRACTION = 0.01


def cases():
    """Deduplicate line 1 across interpretations of the line 2 first date."""
    ref = read(audit("project_case"))
    require(ref["elapsed_march_2021_to_october_2022"] == 19, "Project window")
    _, lines = clocks(timings())
    items = {}
    for convention, slack, line, lag, r in lines:
        label = "first" if line == "first" else "second_" + convention
        key = label, lag, r
        items[key] = min(slack, items.get(key, slack))
    for (label, lag, r), extra in sorted(items.items()):
        yield label, lag, r, extra


def service(p, rate):
    """Lifetime services per start, measured from the first service date."""
    s = (1 - p.depreciation) * rate
    return sum(g * s**a for a, g in enumerate(p.ramp_weights)) + s**p.ramp_length / (1 - s)


def bounds(p):
    """Bounds over all admissible monotone profiles for the given L, R, delta.

    Under the anchor's W choices, w >= a0 (1-omega)^(1/(epsilon-1))
    by the CES price index. W's E33 and E34 imply N^2 - d N = 1 with
    d=-(1-beta)b_W/w. By E09 P >= w/AL, hence downstream labor is at
    least alpha_n/(alpha_s+alpha_c)*Q/AL. E38 now bounds Q. This gives
    J <= Qmax/(u*Amin) with u=Q/Ke. E13-E16 give an increasing lower
    bound on marginal benefits and a decreasing upper bound on costs.
    The crossing bounds u, even when a nonnegative capacity rent is allowed.
    """
    b, s, lag, r = p.beta, 1 - p.depreciation, p.construction_lag, p.ramp_length
    require(p.epsilon > 1 and p.anchor_bonds[0] <= 0 and
            p.gamma[0] == p.labor_elasticity_power == p.labor_weight == 1, "W branch")
    wage_floor = p.a0 * (1 - p.omega_bar)**(1 / (p.epsilon - 1))
    d = -(1 - b) * p.anchor_bonds[0] / wage_floor
    n_max = (d + sqrt(d*d + 4)) / 2
    q_max = n_max * p.al / (1 + p.labor_share / (p.alpha_s + p.alpha_c))
    a_min = s**r / p.depreciation
    pv_min = b**lag * (s*b)**r / (1 - s*b)
    load = p.alpha_q * p.nu_q / (p.nu_q + 1)
    slope = p.chi_j + p.congestion * sum(1 + b**k for k in range(1, lag))

    def difference(u):
        return pv_min * load * u**(p.nu_q + 2) - p.pj_bar*u - slope*q_max/a_min

    cap = brentq(difference, 0, 1) + 1e-10 if difference(1) > 0 else 1.
    require(difference(cap) >= 0 or cap == 1, "Utilization bound")
    return dict(service_inf=a_min, service_sup=1 / p.depreciation,
                pv_inf=pv_min, pv_sup=b**lag / (1 - b*s), util_upper=cap, slope=slope)


@lru_cache(maxsize=None)
def spectrum(lag, beta, chi, omega):
    """Discounted E07 cost only. No assertion about optimality or other terms.

    The Fourier symbol of the start Hessian is chi + omega*P(cos(theta)).
    Its minimum bounds the Rayleigh quotient on any finite support. Evaluate
    both endpoints and all real interior critical points of the polynomial.
    """
    poly = Chebyshev([0.] + [2*beta**(h/2) for h in range(1, lag)])
    nodes = [-1., 1.]
    for z in poly.deriv().roots():
        if abs(z.imag) < 1e-10 and -1 < z.real < 1:
            nodes.append(float(z.real))
    ratio = -float(min(poly(np.asarray(nodes)))) if lag > 1 else 0.
    return chi - omega*ratio, ratio


def direction(p):
    """Finite oscillatory start shift. Exactly extinguish the mature tail.

    x[t] = beta^(t/2) dJ[t]. Tail after the last cohort matures is
    proportional to sum_t s^(N-1-t) dJ[t]. Requiring zero does not depend
    on g. The investment Hessian has off-diagonals omega*beta^(h/2),
    h=1,...,L-1. Normalize x to measure curvature per unit discounted norm.
    """
    t = np.arange(N)
    lag, b, s = p.construction_lag, p.beta, 1 - p.depreciation
    x = np.sin(4.5*t / (lag - 0.5)) * np.sin(np.pi*t / (N - 1))
    tail = (s*sqrt(b))**(N-1-t)
    x -= tail * ((tail @ x) / (tail @ tail))
    x /= np.linalg.norm(x)
    dj = x / b**(t / 2)
    close(dj @ s**(N-1-t), 0., 1e-12)
    hess = p.chi_j + 2*p.congestion*sum(
        b**(h/2) * (x[h:] @ x[:-h]) for h in range(1, lag)
    )
    return dj, float(hess)


def adjustment(p, dj, weights):
    """Discounted sum of squared changes in effective services."""
    n = len(dj) + p.construction_lag + p.ramp_length
    offset = np.arange(n - p.construction_lag)
    unit = np.ones(len(offset))
    unit[:p.ramp_length] = weights
    unit *= (1 - p.depreciation)**offset
    dk = np.convolve(dj, np.r_[np.zeros(p.construction_lag), unit])[:n]
    close(dk[-1], 0., 1e-12)
    return float(p.beta**np.arange(n) @ np.diff(dk, prepend=0.)**2)


def deviations(p, s0, c0, dj, curvature):
    """Hold Q/Ke constant. Rebalance b_I at fixed prices until the last date.

    E06 apart from the adjustment term, wages and sales are now linear.
    E09/E16 cancel first-order gains. Verify both signs and the exact quadratic
    consumption gain using the original E33 budget, next_state and debt floor.
    The terminal date restores lagged Q, bonds and every physical state.
    """
    length = len(dj) + p.construction_lag + p.ramp_length + 1
    util = c0.q / effective_capacity(s0, p)
    step = FRACTION * c0.investment / max(abs(dj))
    min_slack, max_err, max_tail, gains = float("inf"), 0., 0., []
    for sign in (1, -1):
        state = s0
        for t in range(length):
            k = effective_capacity(state, p)
            j = c0.investment + (sign*step*dj[t] if t < len(dj) else 0.)
            c = replace(c0, q=util*k, investment=j, consumption=c0.consumption.copy(),
                        next_bonds=c0.next_bonds.copy())
            residual = budgets(state, c, p)[1]
            if t + 1 == length:
                c.consumption[1] -= residual
                gains.append(float(-residual * p.beta**t))
            else:
                c.next_bonds[1] -= c.gross_rate * residual
            slack = c.next_bonds[1] - p.debt_floors[1]
            min_slack = min(min_slack, float(slack))
            require(min(c.q, k-c.q, j, c.consumption[1], slack, k - state.commitment_prev) > 0,
                    "Individual feasibility")
            max_err = max(max_err, abs(float(budgets(state, c, p)[1])))
            state = next_state(state, c, np.zeros(4), p)
        max_tail = max(max_tail, float(max(abs(state_vector(state) - state_vector(s0)))))
    predicted = float(-0.5*step**2 * curvature)
    for gain in gains:
        close(gain, predicted, 2e-13)
        require(gain * predicted > 0, "Gain sign")
    require(max_tail < 1e-12 and max_err < 1e-12, "Terminal and E33 check")
    return dict(months=length, pv_gain_plus=gains[0], pv_gain_minus=gains[1],
                predicted_gain=predicted, min_debt_slack=min_slack,
                max_budget=max_err, max_terminal=max_tail)


def inspect(configured):
    anchor = solve_anchor(configured)
    p, c, state = anchor["parameters"], anchor["choice"], anchor["state"]
    lim = bounds(p)
    k = effective_capacity(state, p)
    u = c.q / k
    close(k / c.investment, service(p, 1.), 1e-10)
    close(c.investment, p.depreciation * (state.mature + sum(state.ramp)), 1e-12)
    pv = p.beta**p.construction_lag * service(p, p.beta)
    rent = p.alpha_q * p.nu_q / (p.nu_q + 1) * u**(p.nu_q + 1)
    close(pv*rent, p.pj_bar + lim["slope"]*c.investment, 1e-11)
    require(0 < u <= lim["util_upper"] < 1 and
            lim["pv_inf"]-1e-12 <= pv <= lim["pv_sup"]+1e-12, "Stationary bounds")
    dj, hess = direction(p)
    floor, ratio = spectrum(p.construction_lag, p.beta, p.chi_j, p.congestion)
    require(hess >= floor - 1e-12, "Minimum of E07 spectrum")
    # Any monotone g in the closure is a convex mixture of the R+1 steps.
    # Adjustment costs are convex in g. Their maximum occurs at a vertex.
    r = p.ramp_length
    worst = max(adjustment(p, dj, [0.]*a + [1.]*(r-a)) for a in range(r+1))
    total = hess + p.adjustment_q*u*u*adjustment(p, dj, p.ramp_weights)
    upper = hess + p.adjustment_q*lim["util_upper"]**2*worst
    require(total <= upper + 1e-12, "Adjustment bound")
    return dict(L=p.construction_lag, R=r, delta=p.depreciation,
                J=float(c.investment), K=k, Q=float(c.q), P=float(c.spot), utilization=float(u),
                capacity_slack=float(k-c.q), service=k/float(c.investment), pv=pv, **lim,
                raw=anchor["audit"]["max_abs_residual"], starts_curvature=hess,
                e07_floor=floor, min_chi_over_omega=ratio,
                net_curvature=float(total), upper_all_g=upper, **deviations(p, state, c, dj, total))


def run():
    p = Parameters()
    ref = inspect(p)
    require(p.construction_lag == 3, "Synthetic clock")
    # Minimize chi+2*omega*(sqrt(beta)*cos(w)+beta*cos(2w)) over frequencies.
    lower = p.chi_j - 2*p.congestion*(p.beta + 1/8)
    floors = {str(l): spectrum(l, p.beta, p.chi_j, p.congestion)[0] for l in range(1, 18)}
    close(lower, floors["3"], 1e-12)
    rows = [dict(line="benchmark", extra_month=0, exit="synthetic", **ref)]
    for label, lag, r, extra in cases():
        for key, delta in EXIT.items():
            if delta == 0:
                continue  # No stationary replacement with positive starts.
            config = replace(p, construction_lag=lag, depreciation=delta,
                             ramp_weights=tuple((i+1)/(r+1) for i in range(r)))
            rows.append(dict(line=label, extra_month=extra, exit=key, **inspect(config)))
    project = rows[1:]
    primary = [x for x in project if not x["extra_month"] and x["exit"] == "synthetic"]

    def extent(field):
        return [f(x[field] for x in primary) for f in (min, max)]

    summary = dict(
        scope="Per-line Yongxing dates, linear ramp examples. Fixed prices for unilateral "
              "producer deviations. Unknown monotone g bounded conditionally on an interior "
              "stationary anchor. No stochastic re-solve, industry fit or default changes.",
        orientation="Post hoc constructive counterexample. Dates by separate line, no extra month "
                    "then new dates with one extra month. Main comparison uses 3% monthly exit. "
                    "Zero exit excluded from stationary cases. E07 spectrum alone is not a test "
                    "of household optimality. Budget errors refer to the individual deviation.",
        construction_months=sorted({x["L"] for x in project}), shifted_starts=N,
        peak_fraction=FRACTION, benchmark=ref, benchmark_e07_lower=lower,
        e07_spectrum_minimum=floors, chi_over_omega=p.chi_j/p.congestion,
        positive_exit_rates={k: v for k, v in EXIT.items() if v > 0},
        primary_dates=len(primary), primary_utilization=extent("utilization"),
        primary_J=extent("J"), primary_P=extent("P"), primary_K=extent("K"),
        primary_Q=extent("Q"), primary_upper_all_g=extent("upper_all_g"),
        threshold_chi_over_omega=extent("min_chi_over_omega"),
        project_cases=len(project), project_no_extra=sum(x["extra_month"] == 0 for x in project),
        both_signs_better=sum(min(x["pv_gain_plus"], x["pv_gain_minus"]) > 0 for x in project),
        negative_bound=sum(x["upper_all_g"] < 0 for x in project),
        worst_upper_all_g=max(x["upper_all_g"] for x in project),
        min_gain=min(min(x["pv_gain_plus"], x["pv_gain_minus"]) for x in project),
        max_raw=max(x["raw"] for x in rows), max_budget=max(x["max_budget"] for x in rows),
        max_terminal=max(x["max_terminal"] for x in rows),
        max_gain_error=max(abs(x[k]-x["predicted_gain"]) for x in rows
                           for k in ("pv_gain_plus", "pv_gain_minus")),
        min_debt_slack=min(x["min_debt_slack"] for x in rows),
    )
    return summary, rows


if __name__ == "__main__":
    print(json.dumps(run()[0], indent=2, allow_nan=False))

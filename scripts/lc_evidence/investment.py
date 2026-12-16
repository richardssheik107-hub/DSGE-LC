"""Necessary interior E09/E13/E16 conditions, construction curvature and monetary units."""

import argparse
import json
from functools import lru_cache
from math import fsum
from pathlib import Path
from statistics import fmean

import numpy as np
from numpy.polynomial import Chebyshev

from model.dsge.parameters import Parameters
from model.dsge.steady_state import solve_anchor, stationary_queues, stationary_shadows

from .record import (
    HERE,
    ROOT,
    audit,
    check_hashes,
    close,
    doc,
    fingerprints,
    finish,
    mapped,
    measurement,
    months,
    private_directory,
    read,
    require,
)

DESIGN = HERE / "investment_scope.json"
P = read(DESIGN)
CAP = HERE / "capacity_scope.json"
CHOICES = read(CAP)
FILES = [
    Path(__file__).resolve(),
    DESIGN,
    CAP,
    audit("project_case"),
    audit("capacity"),
    doc("measurement"),
    ROOT / "docs/06_equation_chain.md",
    *(
        ROOT / "model/dsge" / f
        for f in ("parameters.py", "steady_state.py", "state.py", "economy.py", "residuals.py")
    ),
]


def life(factor, g):
    require(0 <= factor < 1, "Finite discounted service")
    return fsum(w * factor**i for i, w in enumerate(g)) + factor ** len(g) / (1 - factor)


def average_and_marginal(j, pj, chi, omega, L, beta):
    require(j > 0 and pj > 0 and min(chi, omega) >= 0 and L >= 1 and 0 < beta < 1, "Domain")
    avg = pj + (0.5 * chi + omega * (L - 1)) * j
    future = omega * j * fsum(beta**i for i in range(1, L))
    marginal = pj + chi * j + omega * (L - 1) * j + future
    close(2 * avg - marginal, pj + omega * j * fsum(1 - beta**i for i in range(1, L)))
    require(avg <= marginal < 2 * avg, "Marginal/average bound")
    return avg, marginal, future


def anchor_checks():
    p = Parameters()
    a = solve_anchor(p)
    v = a["choice"]
    require(a["audit"]["passed"], "Original stationary conditions")
    m, b, z = stationary_queues(v.investment, p)
    k = m + z @ p.ramp_weights
    u = v.q / k
    beta = p.beta
    g = p.ramp_weights
    A, B, f = average_and_marginal(v.investment, p.pj_bar, p.chi_j, p.congestion, p.construction_lag, beta)
    gross = (v.spot - p.m_bar - v.wage / p.al - p.alpha_q * u**p.nu_q / (p.nu_q + 1)) / v.spot
    rent = v.spot * gross * u
    t = beta**p.construction_lag * life(beta * (1 - p.depreciation), g)
    close(rent, p.alpha_q * p.nu_q / (1 + p.nu_q) * u ** (p.nu_q + 1))
    close(B, rent * t)
    close(gross, B / (v.spot * u * t))
    close(stationary_shadows(rent, v.investment, p)[-1] + f, B)
    close(k, v.investment * life(1 - p.depreciation, g))
    close(
        A * v.investment,
        p.pj_bar * v.investment + 0.5 * p.chi_j * v.investment**2 + p.congestion * v.investment * sum(b),
    )
    return {
        "average_over_spot": round(float(A / v.spot), 10),
        "marginal_over_average": round(float(B / A), 10),
        "operating_spread": round(float(gross), 10),
        "investment_resource_share": round(float(A * v.investment / (v.q * v.spot)), 10),
        "implied_constant_cost_share": round(float((v.wage / p.al + p.m_bar) / v.spot), 10),
    }


@lru_cache(None)
def service(L, g, delta):
    # Confirm both sums against the existing deterministic shadow-price and queue recursions.
    from dataclasses import replace

    beta = P["beta"]
    a = 1 - delta
    p = replace(Parameters(), beta=beta, construction_lag=L, ramp_weights=g, depreciation=delta)
    m, b, z = stationary_queues(1, p)
    D = life(a, g)
    T = beta**L * life(beta * a, g)
    close(m + z @ g, D)
    close(m + sum(z), 1 / delta)
    close(stationary_shadows(1, 1, p)[-1] + p.congestion * sum(beta**i for i in range(1, L)), T)
    require(T < D and len(b) == L - 1, "Discount order")
    return D, T


def spread_screen(a_lower, a_upper, u_low, u_high, D, T, nu):
    require(0 < a_lower <= a_upper and 0 < u_low <= u_high < 1 and D > T > 0 and nu > 0, "Inversion domain")
    low = a_lower / (u_high * T)
    high = 2 * a_upper / (u_low * T)
    boundary = nu / (1 + nu)
    return {
        "min_required_spread": low,
        "outer_sup_spread": high,
        "min_loading_share": low / boundary,
        "outer_sup_loading_share": high / boundary,
        "min_resource_share": a_lower / (u_high * D),
        "max_resource_share": a_upper / (u_low * D),
        "cap_on_marginal_ratio_best": boundary / low,
        "cap_on_marginal_ratio_worst": 2 * boundary / high,
        "no_positive_constant_cost_possible": bool(low >= boundary),
        "some_combinations_excluded": bool(high > boundary),
        "min_net_operating_share": low * (1 - T / D),
    }


def curvature(L, beta, chi, omega):
    # Discounted cost form in x_t=beta^(t/2)dJ_t is Toeplitz.
    # The lower spectral edge is the minimum over x=cos(theta) in [-1,1].
    poly = Chebyshev([0.0, *(2 * beta ** (0.5 * i) for i in range(1, L))])
    roots = poly.deriv().roots()
    candidates = [-1.0, 1.0] + [float(z.real) for z in roots if abs(z.imag) < 1e-10 and -1 < z.real < 1]
    x = min(candidates, key=poly)
    value = float(poly(x))
    theta = np.arccos(x)
    close(value, fsum(2 * beta ** (0.5 * i) * np.cos(i * theta) for i in range(1, L)))
    # Grid only checks the global minimum calculation.
    grid = np.linspace(0, np.pi, 20001)
    empirical = float(np.min(poly(np.cos(grid))))
    require(-1e-9 < empirical - value < 1e-4, "Polynomial extrema")
    return {
        "lag": L,
        "linear_coefficient": round(value, 10),
        "omega_over_chi_limit": round(-1 / value, 9) if value < 0 else None,
        "omega_ceiling_at_current_chi": round(-chi / value, 9) if value < 0 else None,
        "margin": round(chi + omega * value, 10),
        "discounted_construction_psd": bool(chi + omega * value >= -P["tol"]),
    }


def references(home):
    reports = mapped(measurement(home, "开工与产量.csv"), "month")
    monthly = mapped(measurement(home, "months_local.csv", "计算结果"), "month")
    prices = [float(monthly[m]["cpi"]) for m in months(*P["cpi_window"])]
    for period, dates in P["periods"].items():
        ms = months(*dates)
        require(all(reports[m]["reliable_pair"] == "True" for m in ms), "Output period")
        p = fmean(float(monthly[m]["P"]) / float(monthly[m]["cpi"]) for m in ms)
        q = fsum(float(reports[m]["mica_t"]) for m in ms)
        u0, u1 = [q / fsum(float(reports[m]["mica_" + k + "_t"]) for m in ms) for k in ("hi", "lo")]
        for quote in read(audit("project_case"))["investment_scales"]:
            x = quote["per_monthly_t"]
            yield {
                "period": period,
                "first": ms[0],
                "last": ms[-1],
                "n": len(ms),
                "price_proxy": p,
                "u_low": u0,
                "u_high": u1,
                "quote": quote["concept"],
                "A_over_P_low": x / max(prices) / p,
                "A_over_P_high": x / min(prices) / p,
            }


def compute(home, out):
    directory = private_directory(out)
    anchor = anchor_checks()
    refs = list(references(home))
    cases = []
    strata = {}
    for r in refs:
        group = []
        for L in P["lag"]:
            for g in P["ramp_keys"]:
                for dep in P["depreciation_keys"]:
                    delta = CHOICES["depreciation"][dep]
                    D, T = service(L, tuple(CHOICES["ramp"][g]), delta)
                    checks = spread_screen(
                        r["A_over_P_low"], r["A_over_P_high"], r["u_low"], r["u_high"], D, T, P["nu"]
                    )
                    item = dict(
                        period=r["period"], concept=r["quote"], L=L, ramp=g, decay=dep, D=D, T=T, **checks
                    )
                    cases.append(item)
                    if L != 3:
                        group.append(item)
        strata[r["period"] + "/" + r["quote"]] = {
            "combinations": len(group),
            "lowest_spread_pct": round(min(x["min_required_spread"] for x in group) * 100, 4),
            "largest_outer_sup_pct": round(max(x["outer_sup_spread"] for x in group) * 100, 4),
            "lower_bound_exceeds_synthetic_spread": sum(
                x["min_required_spread"] > anchor["operating_spread"] for x in group
            ),
            "entirely_excluded": sum(x["no_positive_constant_cost_possible"] for x in group),
            "partially_excluded": sum(
                x["some_combinations_excluded"] and not x["no_positive_constant_cost_possible"]
                for x in group
            ),
        }
    p = Parameters()
    edges = [curvature(k, p.beta, p.chi_j, p.congestion) for k in P["lag"]]
    report = {
        "sha256_lf": fingerprints(FILES),
        "anchor_recheck": anchor,
        "screens": len(cases),
        "units": "Economic shares as fractions unless pct. Capacity in tonnes per month. Both ends monetary and rounding sensitivity only.",
        "interpretation": "Stationary interior first-order restrictions. Separate industry and project measurements, not profits, a growth model or a parameter fit. If observations proxy pJ alone there is no upper bound from average costs. Every case uses a cross-product screen, not a joint confidence set.",
        "excluding_synthetic_lag": strata,
        "construction_edges": edges,
        "construction_cost_curvature_only": True,
        "full_equilibrium_rejected": False,
        "industry_calibrated": False,
        "defaults_modified": False,
        "local_replay": "python -m scripts.lc_evidence.investment --home HOME --out NEW",
    }
    return finish(
        directory,
        report,
        {"价格与开工情景.csv": refs, "稳态必要条件.csv": cases, "投资曲率边界.csv": edges},
    )


def verify():
    r = read(audit("investment"))
    check_hashes(r, FILES)
    require(
        len(P["periods"]) * 3 * len(P["lag"]) * len(P["ramp_keys"]) * len(P["depreciation_keys"])
        == r["screens"],
        "Full grid",
    )
    for k, v in anchor_checks().items():
        close(v, r["anchor_recheck"][k])
    require(r["construction_cost_curvature_only"] and not r["industry_calibrated"], "Attribution")
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    require((a.home is None) == (a.out is None), "Supply both paths or none")
    v = compute(a.home, a.out) if a.home else verify()
    print(
        json.dumps(
            [
                v["anchor_recheck"],
                v["screens"],
                v["excluding_synthetic_lag"]["full/transfer"],
                v["construction_edges"][-1],
            ]
        )
    )

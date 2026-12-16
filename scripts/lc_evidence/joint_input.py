"""Can measured input shares and project scale jointly fit a stationary interior spread?

Eliminate the unobserved loading using E09, E13 and E16. No changes to any
economic primitive or the dynamic equilibrium policy. The reported project
and domestic production are different units. This test is conditional on
the proposed measurement, normalization and stationarity assumptions.
"""

import argparse
import itertools
import json
from dataclasses import replace
from functools import lru_cache
from math import fsum, prod
from pathlib import Path

from model.dsge.parameters import Parameters
from model.dsge.steady_state import stationary_queues, stationary_shadows

from . import anju, cost, investment
from .record import (
    HERE,
    audit,
    check_hashes,
    close,
    fingerprints,
    finish,
    mapped,
    measurement,
    months,
    private_directory,
    read,
    require,
    rows,
)

SPEC = HERE / "joint_input_scope.json"
PLAN = read(SPEC)
FILES = list(
    dict.fromkeys(
        [
            *anju.FILES,
            *investment.FILES,
            *cost.FILES,
            SPEC,
            Path(__file__).resolve(),
            HERE / "anju.py",
            HERE / "investment.py",
            audit("anju"),
            audit("investment"),
        ]
    )
)
NU = PLAN["nu"]
BASE = Parameters()
GAS = 1414.5
SULFATE = 71362 / 20000


def difference(t0, t1):
    return len(months(t0, t1)) - 1


def clocks():
    yield {
        "origin": "synthetic",
        "commission": "synthetic",
        "full": "synthetic",
        "L": BASE.construction_lag,
        "R": len(BASE.ramp_weights),
    }
    v = PLAN["durations"]
    for a, b, c in itertools.product(v["begins"], v["enters"], v["full"]):
        yield {"origin": a, "commission": b, "full": c, "L": difference(a, b), "R": difference(b, c)}


@lru_cache(None)
def services(beta, delta, L, R, synthetic):
    require(0 < beta < 1 and 0 < delta < 1 and L >= 1 and R > 0, "Discount")
    s = beta * (1 - delta)
    carry = beta**L / (1 - s)
    if synthetic:
        g = BASE.ramp_weights
        require(L == BASE.construction_lag and len(g) == R, "Original technology")
        low = high = beta**L * investment.life(s, g)
    else:
        low, high = carry * s**R, carry
        g = tuple((j + 1) / (R + 1) for j in range(R))
    # Independent checks with the project's actual queue and shadow recursion.
    p = replace(BASE, beta=beta, depreciation=delta, construction_lag=L, ramp_weights=g)
    k, b, z = stationary_queues(1.0, p)
    close(k + z @ g, investment.life(1 - delta, g))
    close(k + sum(z), 1 / delta)
    check = stationary_shadows(1.0, 1.0, p)[-1] + p.congestion * fsum(beta**j for j in range(1, L))
    close(check, beta**L * investment.life(s, g))
    require(0 < low and low - 1e-10 <= check <= high + 1e-10 and len(b) == L - 1, "Shadow envelope")
    return low, high


def room(P, M, A, u, T, nu=NU):
    require(
        P > 0 and M > 0 and 0 < A[0] <= A[1] and 0 < u[0] <= u[1] < 1 and 0 < T[0] <= T[1] and nu > 0,
        "Positive bridge values",
    )
    h = (1 + 1 / nu) * A[0] / (u[1] * T[1])
    upper = P - M - h
    lower = P - M - (1 + 1 / nu) * (2 * A[1]) / (u[0] * T[0])
    minimum_service = (1 + 1 / nu) * A[0] / (u[1] * (P - M)) if P > M else None
    require(
        lower < upper and (upper > 0) == (minimum_service is not None and T[1] > minimum_service),
        "Eliminated constraint",
    )
    return {
        "T_required_best": minimum_service,
        "T_lower_limit": T[0],
        "T_high": T[1],
        "min_marginal_load_share": h / P,
        "infimum_room": lower,
        "max_room": upper,
        "max_room_share": upper / P,
        "sign": "none" if upper <= 0 else ("all" if lower >= 0 else "mixed"),
        "gas_only_outer_cap_if_positive": upper / GAS if upper > 0 else None,
        "minimum_offset_per_t_lc": max(0.0, -upper),
        "equivalent_if_sulfate_only": max(0.0, -upper) / SULFATE,
    }


def robust_u(report, dates):
    total = fsum(float(report[t]["sc_t"]) for t in dates)
    require(
        all(report[t]["reliable_pair"] == "True" and float(report[t]["sc_t"]) > 0 for t in dates),
        "Printed utilization only",
    )
    interval = [total / fsum(float(report[t]["sc_" + k + "_t"]) for t in dates) for k in ("hi", "lo")]
    for v, du in zip(interval, (-0.5, 0.5), strict=True):
        close(
            v,
            total / fsum(100 * float(report[t]["sc_t"]) / (float(report[t]["sc_pct"]) + du) for t in dates),
        )
    return interval


def compare(home, cost_folder, meta):
    reports = mapped(measurement(home, "开工与产量.csv"), "month")
    hc = mapped(measurement(home, "months_local.csv", "计算结果"), "month")
    name = "五项水平.csv"
    inputs = mapped(rows(cost_folder / name, cost.verify()["local_sha256"][name]), "month")
    discount = [float(hc[t]["cpi"]) for t in months(*PLAN["cpi_sensitivity"])]
    for label, span in PLAN["windows"].items():
        all_dates = months(*span)
        dates = [t for t in all_dates if inputs[t]["sichuan5"]]
        missing = [t for t in all_dates if t not in dates]
        u = robust_u(reports, dates)
        uall = robust_u(reports, all_dates)
        for t in all_dates:
            close(float(hc[t]["cpi"]), float(inputs[t]["cpi"]))
        for mode in PLAN["weights"]:
            w = {t: 1.0 if mode == "equal_month" else float(reports[t]["sc_t"]) for t in all_dates}
            deflated = {t: w[t] / float(hc[t]["cpi"]) for t in all_dates}
            base = fsum(w[t] for t in dates)
            M = fsum(deflated[t] * float(inputs[t]["sichuan5"]) for t in dates)
            P = fsum(deflated[t] * float(hc[t]["P"]) for t in dates)
            P2 = fsum(deflated[t] * float(hc[t]["P"]) for t in all_dates)
            for source, scale in itertools.product(PLAN["scales"], PLAN["tonnes"]):
                a = (meta["scales_fen"][source] / 100) * 12 / meta[scale]
                require(meta[scale] in (20000, 23000), "Capacity conversion")
                yield {
                    "period": label,
                    "weight": mode,
                    "investment_basis": source,
                    "capacity_basis": scale,
                    "calendar_n": len(all_dates),
                    "complete_n": len(dates),
                    "excluded": "|".join(missing),
                    "P": P / base,
                    "M": M / base,
                    "M_over_P": M / P,
                    "A_low": a / max(discount),
                    "A_high": a / min(discount),
                    "u_low": u[0],
                    "u_high": u[1],
                    "u_all_high": uall[1],
                    "total_weight": fsum(w.values()),
                    "weight_missing": fsum(w[t] for t in missing),
                    "resource_before_missing": P2 - M,
                }


def missing_cutoff(ref, T):
    """Maximum mean real omitted-month basket for positive room, never an imputation."""
    if not ref["weight_missing"]:
        return None
    available = ref["resource_before_missing"]
    deduction = (1 + 1 / NU) * ref["total_weight"] * ref["A_low"] / (ref["u_all_high"] * T)
    threshold = (available - deduction) / ref["weight_missing"]
    close(available - threshold * ref["weight_missing"], deduction, 1e-6)
    return threshold


def calculate(refs):
    for obs in refs:
        A = obs["A_low"], obs["A_high"]
        u = obs["u_low"], obs["u_high"]
        for duration, rate, k in itertools.product(clocks(), PLAN["rates"], PLAN["exit"]):
            beta = PLAN["rates"][rate]
            delta = investment.CHOICES["depreciation"][k]
            T = services(beta, delta, duration["L"], duration["R"], duration["origin"] == "synthetic")
            limit = room(obs["P"], obs["M"], A, u, T)
            yield {
                **obs,
                **duration,
                "rate": rate,
                "beta": beta,
                "exit": k,
                "delta": delta,
                **limit,
                "missing_basket_real_ceiling": missing_cutoff(obs, T[1]),
            }


def groups(cases):
    selected = [v for v in cases if v["origin"] != "synthetic"]
    for rate, exit_key, tag in itertools.product(
        PLAN["rates"], PLAN["exit"], ("all", "post_q3", "design_post_q3", "review_to_first_bag")
    ):
        group = [r for r in selected if r["rate"] == rate and r["exit"] == exit_key]
        if tag != "all":
            group = [r for r in group if r["period"] == "post_q3" and r["weight"] == "equal_month"]
        if tag in {"design_post_q3", "review_to_first_bag"}:
            group = [r for r in group if r["capacity_basis"] == "design_t_per_year"]
        if tag == "review_to_first_bag":
            group = [
                r for r in group if r["origin"] in ("2022-07", "2022-10") and r["commission"] == "2023-12"
            ]
        yield {
            "rate": rate,
            "exit": exit_key,
            "sample": tag,
            "n": len(group),
            **{k: sum(v["sign"] == k for v in group) for k in ("all", "mixed", "none")},
            "least_optimistic_max_share": round(min(v["max_room_share"] for v in group), 7),
            "most_optimistic_max_share": round(max(v["max_room_share"] for v in group), 7),
            "no_positive_missing_level_would_suffice": sum(
                v["missing_basket_real_ceiling"] is not None and v["missing_basket_real_ceiling"] <= 0
                for v in group
            ),
        }


def count():
    return prod(len(PLAN[k]) for k in ("rates", "exit", "weights", "windows", "tonnes", "scales")) * len(
        list(clocks())
    )


def check_template():
    """Eliminate the same terms in a fully solved synthetic equilibrium."""
    a = investment.solve_anchor(BASE)
    c = a["choice"]
    A, B, _ = investment.average_and_marginal(
        c.investment, BASE.pj_bar, BASE.chi_j, BASE.congestion, BASE.construction_lag, BASE.beta
    )
    k, _, z = stationary_queues(c.investment, BASE)
    u = c.q / (k + z @ BASE.ramp_weights)
    Q = services(BASE.beta, BASE.depreciation, BASE.construction_lag, len(BASE.ramp_weights), True)
    r = room(c.spot, BASE.m_bar, (A, A), (u, u), Q)
    v = c.spot - BASE.m_bar - (1 + 1 / NU) * B / (u * Q[0])
    close(v, c.wage / BASE.al)
    require(r["infimum_room"] < v <= r["max_room"] and a["audit"]["passed"], "Synthetic inverse")
    return {
        "input_share": round(float(BASE.m_bar / c.spot), 10),
        "u": round(float(u), 10),
        "implied_wage_share": round(float(v / c.spot), 10),
        "service": round(float(Q[0]), 10),
    }


def compute(home, cost_folder, out):
    folder = private_directory(out)
    basis = anju.verify()
    require(
        basis["design_units_per_t"]["天然气"] == GAS
        and basis["design_units_per_t"]["无水硫酸钠副产品"] == SULFATE
        and PLAN["rates"]["synthetic"] == BASE.beta
        and NU == BASE.nu_q,
        "Model or unit change",
    )
    refs = list(compare(home, cost_folder, basis))
    cases = list(calculate(refs))
    allgroups = list(groups(cases))
    require(len(cases) == count(), "Cross product")
    shares = [
        {
            **{k: r[k] for k in ["period", "weight", "calendar_n", "complete_n", "excluded"]},
            **{k: round(r[k], 6) for k in ("M_over_P", "u_low", "u_high")},
        }
        for r in refs
        if r["investment_basis"] == "cumulative_transfers" and r["capacity_basis"] == "design_t_per_year"
    ]
    report = {
        "sha256_lf": fingerprints(FILES),
        "design": PLAN,
        "cases": len(cases),
        "grouped": allgroups,
        "aggregates": shares,
        "synthetic_anchor": check_template(),
        "max_lag": max(x["L"] for x in cases),
        "status_keys": {
            "none": "No strictly positive room for wage plus net unmeasured inputs, even at the optimistic corner.",
            "mixed": "The sign changes with the unknown investment margin or other bounds.",
            "all": "Positive room throughout this envelope. Not evidence that any full equilibrium fits.",
        },
        "checks": [
            "Service bounds independently compared with E10-E16 queue and shadow recursions.",
            "The original interior solution recovers wage per LC unit.",
            "Calendar break-even checks use withheld unknowns only algebraically.",
        ],
        "partial_conditions": True,
        "plant_data_verified": False,
        "industry_estimated": False,
        "gas_price_observed": False,
        "sample_interpolated": False,
        "attribution": "Retrospective arithmetic. The best-case sign test is conditional on nonnegative net additions, including unmeasured inputs net of any byproduct credits. Accounting transfers need not equal resource expenditure. Estimated price/quantity paths are not released.",
    }
    return finish(
        folder, report, {"联合口径.csv": refs, "资源余量与临界值.csv": cases, "分组边界.csv": allgroups}
    )


def verify():
    x = read(audit("joint_input"))
    check_hashes(x, FILES)
    require(
        x["design"] == PLAN and x["cases"] == count() and x["synthetic_anchor"] == check_template(),
        "Experiment",
    )
    expected = len(PLAN["rates"]) * len(PLAN["exit"]) * 4
    require(len(x["grouped"]) == expected and len(x["aggregates"]) == 8, "Groups")
    for g in x["grouped"]:
        require(g["all"] + g["none"] + g["mixed"] == g["n"] and g["n"] > 0, "Partition")
    require(
        sum(g["n"] for g in x["grouped"] if g["sample"] == "all") * 13 == x["cases"] * 12, "Timing cross"
    )
    return x


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("home", "cost", "out"):
        cli.add_argument("--" + k, type=Path)
    a = cli.parse_args()
    paths = [a.home, a.cost, a.out]
    require(all(paths) or not any(paths), "Incomplete paths")
    result = compute(*paths) if all(paths) else verify()
    print(
        json.dumps(
            {
                "cases": result["cases"],
                "check": result["synthetic_anchor"],
                "primary": [
                    g
                    for g in result["grouped"]
                    if g["rate"] == "synthetic" and g["sample"] == "review_to_first_bag"
                ],
            }
        )
    )

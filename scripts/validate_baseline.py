"""Verify analytic monthly baseline restrictions against the existing DSGE.

This adds checks of lifetime capacity services, the installed-capacity account,
stationary investment values, and owner income. It neither changes the model nor
fits parameters. The already implemented deterministic anchor is reproduced as
an input, not presented as a newly solved stochastic equilibrium.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import scipy

from model.dsge.economy import budgets, diagnostics, real_costs
from model.dsge.parameters import Parameters
from model.dsge.residuals import evaluate
from model.dsge.state import Branch, effective_capacity, next_state
from model.dsge.steady_state import solve_anchor, stationary_queues, stationary_shadows


def capacity_per_stationary_start(p):
    """Sum undiscounted capacity services of one completed investment cohort."""
    survival = 1.0 - p.depreciation
    ramp = sum(g * survival ** a for a, g in enumerate(p.ramp_weights))
    mature = survival ** p.ramp_length / p.depreciation
    return float(ramp + mature)


def cohort_capacity(age, p):
    """Effective capacity at t+age from one unit started at t, initially empty."""
    if age < p.construction_lag:
        return 0.0
    service_age = age - p.construction_lag
    weight = p.ramp_weights[service_age] if service_age < p.ramp_length else 1.0
    return float(weight * (1.0 - p.depreciation) ** service_age)


def stationary_investment_terms(capacity_rent, investment, p):
    """Closed-form discounted cohort benefits and future own-project congestion."""
    discount_survival = p.beta * (1.0 - p.depreciation)
    unit_value = capacity_rent * (
        sum(g * discount_survival ** a for a, g in enumerate(p.ramp_weights))
        + discount_survival ** p.ramp_length / (1.0 - discount_survival)
    )
    future_congestion = p.congestion * investment * sum(
        p.beta ** k for k in range(1, p.construction_lag)
    )
    return {
        "first_available_capacity_value": float(unit_value),
        "discounted_capacity_benefit": float(p.beta ** p.construction_lag * unit_value),
        "future_congestion_cost": float(future_congestion),
        "current_marginal_start_cost": float(
            p.pj_bar + p.chi_j * investment
            + p.congestion * (p.construction_lag - 1) * investment
        ),
        "net_continuation_value": float(
            p.beta ** p.construction_lag * unit_value - future_congestion
        ),
    }


def capacity_evidence(anchor):
    rows = []
    for lag in (1, 3, 12):
        for weights in ((), (0.6,), (0.45, 0.80), (0.25, 0.55, 0.90)):
            for depreciation in (0.005, 0.03, 0.20):
                p = replace(anchor["parameters"], construction_lag=lag,
                            ramp_weights=weights, depreciation=depreciation)
                # Follow a complete unit cohort, including its entry into the
                # mature stock. This path is a physical probe, not an equilibrium.
                state = replace(anchor["state"], mature=0.0,
                                construction=np.zeros(lag - 1),
                                ramp=np.zeros(len(weights)))
                horizon = lag + len(weights) + 20
                values = [effective_capacity(state, p)]
                installed_errors = []
                for t in range(horizon):
                    g = replace(anchor["choice"], investment=1.0 if t == 0 else 0.0)
                    completed = state.construction[0] if lag > 1 else g.investment
                    installed = state.mature + np.sum(state.ramp)
                    successor = next_state(state, g, np.zeros(4), p)
                    installed_next = successor.mature + np.sum(successor.ramp)
                    installed_errors.append(abs(
                        installed_next - (1.0 - depreciation) * installed - completed
                    ))
                    state = successor
                    values.append(effective_capacity(state, p))
                expected = np.array([cohort_capacity(t, p) for t in range(horizon + 1)])
                # After the sampled mature-capital path, the remaining services
                # form a geometric tail. Summing cohorts is independent of the
                # stationary_queues helper used by the anchor solver.
                tail = values[-1] * (1.0 - depreciation) / depreciation
                lifetime_sum = sum(values) + tail
                coefficient = capacity_per_stationary_start(p)
                investment = 0.37
                mature, construction, ramp = stationary_queues(investment, p)
                steady = replace(anchor["state"], mature=mature,
                                 construction=construction, ramp=ramp)
                g = replace(anchor["choice"], investment=investment)
                steady_next = next_state(steady, g, np.zeros(4), p)
                drift = np.concatenate((
                    [steady_next.mature - steady.mature],
                    steady_next.construction - steady.construction,
                    steady_next.ramp - steady.ramp,
                ))
                rows.append({
                    "L": lag, "R": len(weights), "ramp_weights": list(weights),
                    "monthly_depreciation": depreciation,
                    "effective_capacity_per_start": coefficient,
                    "nominal_installed_capacity_per_start": 1.0 / depreciation,
                    "lifetime_cohort_sum_with_exact_tail": float(lifetime_sum),
                    "cohort_path_max_error": float(np.max(np.abs(expected - values))),
                    "installed_capital_account_max_error": float(max(installed_errors)),
                    "cohort_sum_absolute_error": float(abs(lifetime_sum - coefficient)),
                    "stationary_capacity_ratio_error": float(abs(
                        effective_capacity(steady, p) / investment - coefficient)),
                    "stationary_installed_ratio_error": float(abs(
                        (mature + np.sum(ramp)) / investment - 1.0 / depreciation)),
                    "stationary_queue_max_drift": float(np.max(np.abs(drift))),
                    "delta_effective_capacity_over_starts": float(depreciation * coefficient),
                })
    error_keys = [key for key in rows[0] if key.endswith("error") or key.endswith("drift")]
    return {
        "scope": "physical transition identities across L/R boundaries and depreciation values",
        "cases": rows,
        "case_count": len(rows),
        "maximum_absolute_error": max(row[key] for row in rows for key in error_keys),
        "passed": all(row[key] < 1e-10 for row in rows for key in error_keys),
    }


def stationary_accounts(anchor):
    """Decompose stationary income, then check the original budget/resource code.

    The consumption decomposition overlaps the anchor constructor's algebra;
    matching it is a cross-check, not a second independent budget derivation.
    budgets() and diagnostics() supply the original-equation residual checks.
    """
    p, s, g = anchor["parameters"], anchor["state"], anchor["choice"]
    costs = real_costs(s, g, p)
    downstream_revenue = g.price_b * g.output_b
    operating_incomes = np.array([
        g.wage * g.labor_w,
        g.spot * g.q - g.wage * g.q / p.al
        - costs["production"] - costs["construction"],
        p.phi * downstream_revenue,
        0.0,
    ])
    interest_income = (1.0 - p.beta) * s.bonds
    implied_consumption = operating_incomes + interest_income
    d = diagnostics(s, g, p)
    rows = [{"owner": owner, "bond_face_value": float(s.bonds[i]),
             "operating_or_labor_income": float(operating_incomes[i]),
             "net_interest_income": float(interest_income[i]),
             "consumption_from_income_identity": float(implied_consumption[i]),
             "anchor_consumption": float(g.consumption[i]),
             "budget_residual": float(budgets(s, g, p)[i])}
            for i, owner in enumerate(("W", "I", "D", "F"))]
    errors = {
        "consumption_identity_max_error": float(np.max(np.abs(implied_consumption - g.consumption))),
        "net_bond_face_value": float(np.sum(s.bonds)),
        "net_interest_income": float(np.sum(interest_income)),
        "budget_max_residual": float(np.max(np.abs(budgets(s, g, p)))),
        "resource_residual": d["final_resource_residual"],
        "procurement_ratio_error": float(g.commitment / g.flexible - p.alpha_c / p.alpha_s),
        "flexible_use_share_error": float(g.flexible / g.q - p.alpha_s / (p.alpha_s + p.alpha_c)),
        "planned_use_share_error": float(g.commitment / g.q - p.alpha_c / (p.alpha_s + p.alpha_c)),
        "bond_price_minus_beta": float(1.0 / g.gross_rate - p.beta),
        "forward_minus_spot": float(g.forward - g.spot),
    }
    return {"owners": rows, "checks": errors,
            "consumption_identity_scope": "Stationary income decomposition cross-check; this algebra also appears in the anchor constructor and is not an independent proof.",
            "original_equation_checks": "budget_max_residual uses economy.budgets(); resource_residual uses economy.diagnostics(); these evaluate the original accounts separately from the income decomposition.",
            "downstream_revenue": float(downstream_revenue),
            "downstream_fixed_factor_rent": float(p.phi * downstream_revenue),
            "financial_income_has_domestic_counterparties": bool(
                s.bonds[3] > 0 and abs(np.sum(s.bonds)) < 1e-12
                and abs(np.sum(interest_income)) < 1e-12),
            "passed": all(abs(value) < 1e-10 for value in errors.values())}


def inventory_evidence(anchor):
    p, s, g = anchor["parameters"], anchor["state"], anchor["choice"]
    rows = []
    for inventory in (0.0, 0.01, 0.2):
        current_s = replace(s, inventory_prev=inventory)
        current_g = replace(g, inventory=inventory)
        successor = next_state(current_s, current_g, np.zeros(4), p)
        probe = evaluate(current_s, current_g,
                         [Branch(1.0, np.zeros(4), successor, current_g)], p)
        gap = ((1.0 - p.inventory_survival * p.beta) * g.spot
               + p.storage_linear + p.storage_quadratic * inventory)
        product = inventory * gap
        rows.append({
            "inventory_probe": inventory,
            "analytic_inventory_dual": float(gap),
            "original_equation_inventory_dual": probe["diagnostics"]["inventory_gap"],
            "dual_absolute_error": float(abs(gap - probe["diagnostics"]["inventory_gap"])),
            "analytic_complementarity_product": float(product),
            "original_complementarity_product": probe["residuals"]["E24.inventory.complementarity"],
            "complementarity_absolute_error": float(abs(
                product - probe["residuals"]["E24.inventory.complementarity"])),
            "positive_inventory_rejected_by_own_kkt": bool(inventory > 0 and product > 0),
        })
    return {
        "assumptions": ["constant positive spot and consumption", "beta in (0,1)",
                        "inventory survival in (0,1]", "nonnegative storage coefficients",
                        "no convenience service in the current baseline"],
        "scope": "KKT probes; positive-inventory choices are not claimed to be equilibria",
        "rows": rows,
        "passed": all(max(row["dual_absolute_error"], row["complementarity_absolute_error"]) < 1e-12
                      for row in rows)
        and all(row["analytic_inventory_dual"] > 0 for row in rows)
        and all(row["positive_inventory_rejected_by_own_kkt"] for row in rows[1:]),
    }


def investment_evidence(anchor):
    rows = []
    for lag in (1, 3, 12):
        for weights in ((), (0.45, 0.80)):
            p = replace(anchor["parameters"], construction_lag=lag, ramp_weights=weights)
            rent, investment = 0.04, 0.37
            analytic = stationary_investment_terms(rent, investment, p)
            wm, wb, wz, continuation = stationary_shadows(rent, investment, p)
            u = wz[0] if len(wz) else wm
            rows.append({
                "L": lag, "R": len(weights), **analytic,
                "recursive_continuation_value": float(continuation),
                "first_available_value_absolute_error": float(abs(u - analytic["first_available_capacity_value"])),
                "continuation_absolute_error": float(abs(continuation - analytic["net_continuation_value"])),
            })
    p, g = anchor["parameters"], anchor["choice"]
    actual = stationary_investment_terms(
        anchor["audit"]["diagnostics"]["capital_marginal_value"], g.investment, p)
    anchor_gap = actual["current_marginal_start_cost"] - actual["net_continuation_value"]
    return {"scope": "direct discounted cohort sum versus recursive shadows; actual anchor FOC",
            "cases": rows, "anchor_terms": actual, "anchor_investment_foc_gap": float(anchor_gap),
            "passed": abs(anchor_gap) < 1e-10 and all(
                max(row["first_available_value_absolute_error"], row["continuation_absolute_error"]) < 1e-12
                for row in rows)}


def build_report():
    anchor = solve_anchor()
    p, s, g = anchor["parameters"], anchor["state"], anchor["choice"]
    capacity = capacity_evidence(anchor)
    accounts = stationary_accounts(anchor)
    inventory = inventory_evidence(anchor)
    investment = investment_evidence(anchor)
    files = sorted((ROOT / "model" / "dsge").glob("*.py")) + [
        ROOT / "scripts" / "validate_baseline.py",
        ROOT / "tests" / "test_baseline_validation.py",
    ]
    report = {
        "schema_version": 1,
        "model_id": "LC_DSGE_EQCHAIN_20261126",
        "prepared_on": "2026-12-01",
        "checked_on": "2026-12-01",
        "meeting_date": "2026-12-04",
        "scope": "analytic monthly baseline restrictions and reproduction of the existing deterministic anchor",
        "synthetic_parameters": True,
        "china_calibration_claimed": False,
        "new_stochastic_solver_claimed": False,
        "equation_chain_modified": False,
        "original_anchor_reproduced": {
            "passed": anchor["audit"]["passed"],
            "max_abs_original_residual": anchor["audit"]["max_abs_residual"],
            "shock_scales": list(p.shock_scales),
            "min_consumption": float(min(g.consumption)),
            "capacity_slack": float(effective_capacity(s, p) - g.q),
            "inventory_dual": anchor["audit"]["diagnostics"]["inventory_gap"],
            "minimum_debt_slack": float(min(g.next_bonds[:3] - p.debt_floors)),
            "collateral_slack": anchor["audit"]["diagnostics"]["collateral_slack"],
            "fixed_initial_bond_allocation": list(p.anchor_bonds),
        },
        "capital_stock_and_cohort_checks": capacity,
        "stationary_accounts": accounts,
        "stationary_inventory": inventory,
        "stationary_investment": investment,
        "monthly_frequency_diagnostics": {
            "role": "unit conversion only; not an empirical calibration",
            "beta_month": p.beta,
            "beta_year_implied": p.beta ** 12,
            "annual_net_riskfree_return_at_interior_zero_risk_anchor": p.beta ** -12 - 1.0,
            "depreciation_month": p.depreciation,
            "depreciation_year_implied": 1.0 - (1.0 - p.depreciation) ** 12,
            "inventory_survival_month": p.inventory_survival,
            "inventory_survival_year_implied": p.inventory_survival ** 12,
        },
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in files},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "commands": ["OPENBLAS_NUM_THREADS=1 python scripts/validate_baseline.py",
                     "OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_baseline_validation.py -v"],
    }
    report["passed"] = bool(anchor["audit"]["passed"] and capacity["passed"]
                            and accounts["passed"] and inventory["passed"] and investment["passed"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    report = build_report()
    if args.write_report:
        path = ROOT / "docs" / "validation" / "baseline_20261204.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "passed": report["passed"],
        "physical_cases": report["capital_stock_and_cohort_checks"]["case_count"],
        "maximum_physical_identity_error": report["capital_stock_and_cohort_checks"]["maximum_absolute_error"],
        "original_anchor_residual": report["original_anchor_reproduced"]["max_abs_original_residual"],
        "stationary_investment_foc_gap": report["stationary_investment"]["anchor_investment_foc_gap"],
        "synthetic_parameters": True,
        "report_written": args.write_report,
    }, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

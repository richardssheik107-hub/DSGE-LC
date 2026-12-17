"""Two-date stock and foreign-settlement identities at fixed domestic allocations.

This is an accounting probe. The experiments keep the domestic bond positions,
prices, production, downstream use and investment at the deterministic anchor.
Trading income and foreign assets are assigned to I. No foreign asset Euler
equation or re-optimization is imposed. The foreign account is separate from
the existing domestic bond market. Nothing here extends a frozen policy.
"""

from dataclasses import replace
from math import isfinite, sqrt
from pathlib import Path

import numpy as np

from model.dsge import solve_anchor
from model.dsge.economy import budgets, diagnostics, real_costs
from model.dsge.state import next_state

from .record import ROOT, close, require

FILES = [
    Path(__file__).resolve(),
    ROOT / "docs/06_equation_chain.md",
    *(ROOT / "model/dsge" / f"{k}.py" for k in (
        "parameters", "steady_state", "state", "economy", "residuals", "shocks",
    )),
]
RATIOS = (0.0, 0.01, 0.05, 0.25, 0.50, 1.0)
TERMS = ("on_delivery", "defer", "equal_consumption")
SPREADS = (0.0, 0.01)  # Illustrative cross-check only. No border prices are estimated.
TOL = 1e-12


def threshold(c, p, raw):
    """Reconcile original E24 with E22 and E35, even for a failed numerical row.

    The critical F assumes both pricing conditions hold at fixed q and eta.
    If storage_quadratic > 0, strict exceedance is necessary for positive stock.
    """
    require(not raw["domain_errors"], "Inventory arithmetic needs a defined state")
    r = raw["residuals"]
    q, eta = 1 / c.gross_rate, c.debt_multipliers[1]
    alpha = p.inventory_survival
    require(0 <= eta < q and c.spot > 0 and c.forward > 0 and c.inventory >= 0, "Carry inputs")
    e22, e35 = r["E22.futures_I"], r["E35.bond_euler_WID[1]"]
    marginal = p.storage_linear + p.storage_quadratic * c.inventory
    value = alpha * (q - eta)
    gap = c.spot + marginal - value * c.forward
    correction = alpha * (c.forward * e35 - e22)
    raw_gap = raw["diagnostics"]["inventory_gap"]
    error = abs(raw_gap - gap - correction)
    require(error < TOL, "E24/E22/E35 discrepancy")
    critical = (c.spot + p.storage_linear) / value
    return {
        "entry_forward": float(critical),
        "entry_basis_pct": float(100 * (critical / c.spot - 1)),
        "distance_pct_spot": float(100 * (critical - c.forward) / c.spot),
        "carry_gap_if_priced": float(gap),
        "carry_correction": float(correction),
        "carry_identity_error": float(error),
    }


def _root(linear, quadratic, cash):
    """Positive boundary for linear*d + quadratic*d^2/2 < cash."""
    require(linear >= 0 and quadratic >= 0 and cash > 0, "Nonnegative costs and positive resources")
    if linear == quadratic == 0:
        return float("inf")
    return 2 * cash / (linear + sqrt(linear**2 + 2 * quadratic * cash))


def limits(c, p, spread):
    """Suprema in LC units for positive I-owner consumption at BOTH dates.

    Current and future net final exports X0 and X1 can be signed.
    Terminal foreign claims zero implies X0 + q*X1 = B0 + q*B1.
    """
    require(0 <= spread < 1, "Symmetric border spread")
    q, cash = 1 / c.gross_rate, c.consumption[1]
    buy, sale = (1 + spread) * c.spot, (1 - spread) * c.spot * p.inventory_survival
    net = buy - q * sale
    s, k = p.storage_linear, p.storage_quadratic
    return {
        "on_delivery": float(_root(buy + s, k, cash)),
        "defer": float(min(_root(s, k, cash), _root(net, 0.0, q * cash))),
        "equal_consumption": float(_root(net + s, k, (1 + q) * cash)),
    }


def cycle(anchor, amount, spread, terms):
    """Import d today, re-export alpha*d next date, close the external account.

    B is LC payment to foreigners, A is a domestic claim, X is final exports,
    and Pi = P*N - B is the trading margin accruing to I, possibly negative.
    Domestic budgets use q*A' - A - Pi in addition to the original E33.
    The counterparty has the opposite asset and receives B in exchange for X.
    """
    require(terms in TERMS and isfinite(amount) and amount >= 0, "Physical pulse and terms")
    c, p, state = anchor["choice"], anchor["parameters"], anchor["state"]
    caps = limits(c, p, spread)
    q = 1 / c.gross_rate
    volume = (amount, -p.inventory_survival * amount)
    bill = (c.spot * (1 + spread) * volume[0], c.spot * (1 - spread) * volume[1])
    storage = real_costs(state, replace(c, inventory=amount), p)["storage"]
    pv = bill[0] + q * bill[1] + storage
    first = {"on_delivery": bill[0], "defer": 0.0, "equal_consumption": pv / (1 + q) - storage}[terms]
    claim = (0.0, (first - bill[0]) / q, 0.0)
    exports = (first, bill[1] - claim[1])
    out = []
    for t, (net, payment, x) in enumerate(zip(volume, bill, exports, strict=True)):
        trade_income = c.spot * net - payment
        cons = c.consumption.copy()
        cons[1] -= x + (storage if t == 0 else 0)
        choice = replace(c, inventory=amount if t == 0 else 0.0, consumption=cons)
        accounts = budgets(state, choice, p)
        old, new = claim[t : t + 2]
        omitted_finance = float(accounts[1])
        accounts[1] += q * new - old - trade_income
        d = diagnostics(state, choice, p)
        checks = {
            "lc_balance": choice.q + net + p.inventory_survival * state.inventory_prev
            - choice.flexible - state.commitment_prev - choice.inventory,
            **{f"budget_{j}": residual for j, residual in zip("WIDF", accounts, strict=True)},
            "foreign_budget": x - payment - q * new + old,
            "domestic_bonds": sum(choice.next_bonds),
            "resource_balance": d["final_resource_residual"] - x,
        }
        require(all(abs(e) < TOL for e in checks.values()), "Pulse accounting failure")
        out.append({
            "spread": spread, "terms": terms, "amount_over_Q": float(amount / c.q), "t": t,
            "net_imports": float(net), "inventory": float(choice.inventory),
            "lc_payment": float(payment), "trade_income_I": float(trade_income),
            "old_external_claim": float(old), "new_external_claim": float(new),
            "net_final_exports": float(x), "consumption_I": float(cons[1]),
            "pv_cost": float(pv), "limit_over_Q": float(caps[terms] / c.q),
            "budget_I_without_external_account": omitted_finance,
            "resource_without_final_exports": d["final_resource_residual"],
            **{k: float(e) for k, e in checks.items()},
            "max_error": float(max(map(abs, checks.values()))),
        })
        state = next_state(state, choice, np.zeros(4), p)

    c0, c1 = [r["consumption_I"] for r in out]
    viable = min(c0, c1) > 0
    close((1 + q) * c.consumption[1] - c0 - q * c1, pv, TOL)
    if terms == "equal_consumption":
        close(c0, c1, TOL)
    # E35 for the existing domestic bond, with the anchor's slack debt floor.
    # Leave undefined when consumption violates the domain. Never clip.
    sdf = p.beta * (c1 / c0) ** -p.gamma[1] if viable else None
    out[0]["E35_I_to_next"] = float(q - sdf) if viable else None
    out[0]["E24_dual_to_next"] = float(
        c.spot + p.storage_linear + p.storage_quadratic * amount - p.inventory_survival * sdf * c.spot
    ) if viable else None
    out[1]["E35_I_to_next"] = out[1]["E24_dual_to_next"] = None
    for r in out:
        r["positive_both"] = viable
    return out


def compute():
    """Return an aggregate record plus two tables for the joint phase-five run."""
    anchor = solve_anchor()
    c, p, raw = anchor["choice"], anchor["parameters"], anchor["audit"]
    info = threshold(c, p, raw)
    gap = raw["diagnostics"]["inventory_gap"]
    q = 1 / c.gross_rate
    close(gap, c.spot * (1 - q * p.inventory_survival) + p.storage_linear, TOL)
    require(gap > 0 and c.inventory == 0, "Deterministic inventory regime")
    accounting, carry, bounds = [], [], {}
    for spread in SPREADS:
        caps = limits(c, p, spread)
        bounds[str(spread)] = {k: float(v / c.q) for k, v in caps.items()}
        for ratio in RATIOS:
            amount = ratio * c.q
            for terms in TERMS:
                pair = cycle(anchor, amount, spread, terms)
                accounting.extend(pair)
                require(pair[0]["positive_both"] == (amount < caps[terms]), "Consumption check")
                if spread == 0:
                    close(pair[0]["pv_cost"], gap * amount + p.storage_quadratic * amount**2 / 2, TOL)
            if spread == 0:
                marginal = gap + p.storage_quadratic * amount
                required = (c.spot + p.storage_linear + p.storage_quadratic * amount) / (
                    p.inventory_survival * q
                )
                close(marginal, (required - c.forward) * p.inventory_survival * q, TOL)
                carry.append({
                    "amount_over_Q": ratio, "inventory": float(amount),
                    "marginal_pv_cost": float(marginal),
                    "basis_pct_for_equality": float(100 * (required / c.spot - 1)),
                    "required_forward": float(required),
                    "pv_cost": pair[0]["pv_cost"],
                })

    return {
        "scope": "Synthetic fixed allocation. Trade account owned by I, separate external claims. "
        "Signed final exports, zero terminal claims. No external Euler or credit constraint imposed.",
        "anchor_P": float(c.spot), "anchor_Q": float(c.q), "anchor_cI": float(c.consumption[1]),
        "anchor_E24": float(gap), **info,
        "strict_consumption_suprema_over_Q": bounds,
        "example_at_parity_five_pct_Q": {
            r["terms"]: {
                "cI": [r["consumption_I"], nxt["consumption_I"]],
                "E35_I": r["E35_I_to_next"],
                "E24_dual": r["E24_dual_to_next"],
            }
            for r, nxt in zip(accounting[::2], accounting[1::2], strict=True)
            if r["spread"] == 0 and abs(r["amount_over_Q"] - 0.05) < TOL
        },
        "two_date_cases": len(accounting) // 2,
        "nonpositive_cases": sum(not r["positive_both"] for r in accounting if r["t"] == 0),
        "max_accounting_error": max(r["max_error"] for r in accounting),
        "open_economy_equilibrium_solved": False,
    }, {"buffer_trade.csv": accounting, "buffer_inventory.csv": carry}

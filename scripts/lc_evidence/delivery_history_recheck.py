"""#533. Independently recheck a saved #532 predecessor and its five-step tree."""

from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_book as book, delivery_parent_optimum as predecessor
from .record import ROOT, require


DOC = ROOT / "references/lc_evidence_delivery_history_recheck_20261226.json"
FILES = list(dict.fromkeys([*book.FILES, *predecessor.FILES, DOC, Path(__file__).resolve()]))
CHECK = book.check
DEPTH = 5
SHOCKS = np.array(list(product((-1.0, 1.0), repeat=4)))
STATE = book.K["state"]
RAW = book.K["raw"]
SCALED = book.K["normalized"]


def _layout(x, v):
    require(len(x) == len(v) == DEPTH + 1, "Five transitions and a terminal layer")
    for j, (states, controls) in enumerate(zip(x, v, strict=True)):
        for array, width in ((states, 27), (controls, 32)):
            require(array.shape == (8**j, width) and array.dtype.kind in "iuf"
                    and np.isfinite(array).all(), "Finite canonical state and control layers")


def _peak(*items):
    return max(float(np.max(abs(z))) for z in items)


def _scalar(values, key):
    return float(values[key][0])


def _stock(t, root, control, child, z, cover, denom):
    m = t.m
    survival = m.p.inventory_survival
    require(0 < survival <= 1 and m.loss == survival and 0 < m.e < 1 and 0 < m.late < 1,
            "Original inventory and delivery coefficients")
    q = _scalar(z, "q")
    stock = _scalar(z, "physical")
    free = _scalar(z, "inv")
    q_anchor = float(m.c0.q)
    require(q > 0 and stock > 0 and q_anchor > 0, "Positive end stock and output")
    divisor = q if denom == "ratio" else q_anchor
    target_stock = cover * divisor
    prior_protected = m.e * root[19] / survival
    prior_total = root[18] + prior_protected
    due_next = (1 - m.late) * _scalar(z, "c") + m.late * root[5]
    protected_end = m.e * due_next / survival
    outflow = _scalar(z, "ds") + root[19]
    inferred_total = (stock - q + outflow) / survival
    target_total = (target_stock - q + outflow) / survival
    require(root[18] >= 0 and prior_total > 0 and inferred_total > 0, "Admissible opening inventory")

    errors = dict(
        production_control=abs(q - m.positive_anchor[0] * np.exp(control[0])),
        end_custody=_peak(stock - free - protected_end,
                          _scalar(z, "earmarked") + _scalar(z, "client") - protected_end),
        physical_delivery=_peak(_scalar(z, "due") - root[19],
                                _scalar(z, "physical_delivery") - outflow),
        reverse_stock=abs(inferred_total - prior_total),
        target_stock=abs(stock - target_stock),
        target_normalized=abs(stock / divisor - cover),
        inherited_stock=_peak(child[:, 18] - free, child[:, 19] - due_next,
                              child[:, 18] + m.e * child[:, 19] / survival - stock),
        inherited_output=_peak(child[:, 4] - q),
    )
    return dict(
        opening_free=float(root[18]), opening_protected=float(prior_protected),
        opening_total=float(prior_total), inferred_opening_free=float(inferred_total - prior_protected),
        target_implied_opening_free=float(target_total - prior_protected),
        opening_cover=float(inferred_total / q_anchor), denominator=divisor, end_stock=stock,
        achieved_cover=stock / divisor,
    ), errors


def _predecessor(t, state, z, child, policy):
    """Verify the actual root's current choices against its full successor law."""
    m, p = t.m, t.m.p
    expanded = CHECK.timed.transition(t, state, z)
    require(expanded.shape == (1, 16, 27), "Complete independent successor support")
    model = m.successors(state, z)
    require(model.shape == expanded.shape, "Original model successor layout")
    full = expanded[0]
    decision = np.repeat(policy, 2, axis=0)
    future = t.allocation(full, decision)

    h = np.asarray(z["h"][0])
    quote, plan = _scalar(z, "forward"), _scalar(z, "planned")
    cons, later = np.asarray(z["consumption"][0]), np.asarray(future["consumption"])
    q, spot = np.asarray(future["q"]), np.asarray(future["spot"])
    require(h.shape == (3,) and cons.shape == (4,) and later.shape == (16, 4)
            and q.shape == spot.shape == (16,) and min(cons.min(), later.min(), q.min(), spot.min(), quote, plan) > 0
            and m.link == 0, "Positive four-owner allocations and original planning equation")

    # Absolute SDF masses retain today's marginal utilities and beta.
    gamma = np.asarray(p.gamma[1:])
    sdf = (p.beta / 16) * np.exp((np.log(cons[1:]) - np.log(later[:, 1:])) * gamma)
    mass = sdf.sum(axis=0)
    require(np.isfinite(sdf).all() and min(mass) > 0, "Positive owner discount mass")
    values = spot @ sdf / mass
    gap = values - quote
    raw_quote = (spot - quote) @ sdf
    raw_plan = float((plan - q) @ sdf[:, 0])
    plan_gap = float((plan - q @ sdf[:, 0] / mass[0]) / m.c0.q)
    inherited = _peak(child[:, 11:14] - z["next_bonds"][0, :3], child[:, 14:16] - h[:2],
                      child[:, 16] - quote, child[:, 17] - plan)
    errors = dict(
        successor_state=_peak(expanded - model, full[1::2] - child),
        successor_common=_peak(full[:, 4:] - full[0, 4:]),
        successor_shocks=_peak(full[:, :4] - full[:, :4].mean(axis=0) - SHOCKS * p.shock_scales),
        inherited_choices=inherited,
        portfolio_clearing=abs(float(h.sum())),
        plan_raw=abs(raw_plan),
        plan_scaled=abs(raw_plan / m.qref),
    )
    if t.mode == "near":
        require(t.volume > 0 and t.unit > 0, "Original boxed position units")
        projected, _ = CHECK.risk.intervals(h[None, :], values[None, :], np.array([quote]), t.volume, t.unit)
        direct = CHECK.risk.src.projected(h[None, :], np.array([quote]), values[None, :], t.volume, t.unit)
        errors.update(
            portfolio_projection_crosscheck=_peak(projected - direct),
            quote_raw=_peak(projected),
            quote_scaled=_peak(projected / [m.c0.spot, m.c0.q, m.c0.q]),
            portfolio_volume=float(max(0.0, abs(h).max() - t.volume)),
        )
        regret = _peak(t.volume * abs(gap) - h * gap)
    else:
        require(t.mode == "free", "Original position rule")
        errors.update(quote_raw=_peak(raw_quote, gap), quote_scaled=_peak(gap / m.c0.spot))
        regret = None

    # #493 compares centered innovations and common inherited choices. Its
    # own strict wealth/collateral and near-box gates are useful as a cross-check.
    try:
        legacy = predecessor.necessary(t, full, decision)
    except (ValueError, AssertionError, FloatingPointError) as error:
        legacy_report = dict(applicable=False, reason=type(error).__name__)
    else:
        legacy_report = dict(applicable=True, normalized_kkt=legacy["kkt"],
                             normalized_plan=legacy["plan"], owner_gap=legacy["all_owners"])
        reported = np.array([legacy[k] for k in ("valuation_I", "valuation_D", "valuation_F")])
        errors["legacy_arithmetic"] = _peak(reported - values, legacy["plan"] - plan_gap)
    return dict(
        successors=16, plan_gap=plan_gap, quote_gap=gap.tolist(), discount_mass=mass.tolist(),
        boxed_regret=regret, check_493=legacy_report,
    ), errors


def verify(t, x, v, cover, denom="ratio"):
    """Read-only validation for a caller-authenticated #532 witness and #489 coverage.

    `ratio` divides end physical stock by the solved root production.
    `level` divides it by deterministic anchor production.
    Structurally invalid inputs raise. Numerical discrepancies appear in
    `failed` and `passed`, alongside the full original audit.
    """
    require(denom in ("ratio", "level") and np.isfinite(cover) and cover > 0, "Registered coverage and denominator")
    _layout(x, v)
    m = t.m
    require(t.closure == "worker" and not t.extra and t.lam == 1.0
            and np.array_equal(m.eps, SHOCKS) and np.array_equal(m.prob, np.full(16, 1 / 16))
            and np.array_equal(t.prob, np.full(8, 1 / 8)), "Original worker tree and equal shock kernel")
    center = CHECK.timed.center(t)
    require(center.shape == t.s.shape == (27,) and np.isfinite(t.s).all(), "Finite fixed opening state")
    z = t.allocation(x[0], v[0])
    stock, errors = _stock(t, x[0][0], v[0][0], x[1], z, float(cover), denom)
    # Only free opening inventory changes. Keep positions, forecasts, custody
    # commitments and all external states from the same center.
    errors.update(fixed_center=_peak(t.s[:18] - center[:18], t.s[19:] - center[19:]),
                  stored_root=_peak(x[0][0] - t.s))
    prior, checks = _predecessor(t, x[0], z, x[1], v[1])
    errors.update(checks)

    audit = book.audit(t, x, v, stock["opening_cover"], 0.0)
    limit = float(t.measure(x, v)["limit"])
    margins = book.s.d.margins(t, x, v)
    require(audit["branches"] == 16 * (8**DEPTH - 1) // 7
            and [(s["month"], s["n"]) for s in margins] == [(j, 8**j) for j in range(DEPTH + 1)],
            "Full original sixteen-way audit and all layer margins")
    state_keys = {"fixed_center", "stored_root", "inherited_stock", "inherited_output",
                  "successor_state", "successor_common", "successor_shocks", "inherited_choices",
                  "legacy_arithmetic", "portfolio_projection_crosscheck"}
    limits = {"target_normalized": SCALED, "plan_scaled": SCALED, "quote_scaled": SCALED,
              "portfolio_clearing": book.K["settlement"]}
    failed = {k: float(err) for k, err in errors.items()
              if not err <= (STATE if k in state_keys else limits.get(k, RAW))}
    original_passed = book.s.d.accepted(audit, limit) and all(
        not (row["over"] or row["nonpositive"]) for row in margins)
    return dict(denom=denom, cover=float(cover), stock=stock, predecessor=prior,
                errors={k: float(err) for k, err in errors.items()}, failed=failed,
                scan=audit, limit=limit, margins=margins, passed=bool(not failed and original_passed))

"""Independent worker-closure audit for a common pool of accepted buyer inputs."""
from pathlib import Path

import numpy as np

from . import dispatch_leaf as original
from .record import require

from . import dispatch_common_accounts as accounts, dispatch_common_model as model


FILES = list(dict.fromkeys([*original.FILES,*accounts.FILES,*model.FILES,Path(__file__).resolve()]))
credit, production, peak = original.credit, original.production, original.peak


def _static(m, x, y, stock, z, ledger):
    """Reconstruct both dated receipts, joint use, and the original three clearing rows."""
    p = m.p
    q, w, spot, bond = y[:, 0], y[:, 3], y[:, 4], y[:, 6]
    last_order, due = x[:, 5], x[:, 19]
    prior_order = (due - (1.0 - m.late) * last_order) / m.late
    a = p.inventory_survival
    held = m.pickup_r * last_order
    picked = due - held + a * m.pickup_r * prior_order
    prepared = m.e * ((1.0 - m.late) * y[:, 2] + m.late * last_order) / a
    seller_free = y[:, 17] - m.qref
    received = q + a * x[:, 18] - seller_free - prepared - (1.0 - m.e) * due
    excess = np.maximum(received - m.c0.flexible, 0.0)
    flex_price = spot + m.flex_k * excess

    opening = x[:, 27]
    use = a * opening + received + picked - stock
    require(min(received.min(), picked.min(), use.min(), w.min(), bond.min(),
                flex_price.min()) > 0.0, "Positive terminal receipts, uses and prices")
    fee = p.storage_linear * stock + 0.5 * p.storage_quadratic * stock**2
    dispatch_bill = p.storage_linear * held + 0.5 * m.flex_k * excess**2

    # The tangency weights reconstruct the #803 technology independently.
    # They are not a physical allocation of withdrawals between the two receipts.
    share = p.alpha_s + p.alpha_c
    weight_s, weight_c = p.alpha_s / share, p.alpha_c / share
    revenue = flex_price * use / share
    labor_b = p.labor_share * revenue / w
    output_b = (p.ab * p.fixed_factor**p.phi * labor_b**p.labor_share
                * (weight_s * use)**p.alpha_s * (weight_c * use)**p.alpha_c)
    price_b = revenue / output_b
    price_0 = w / p.a0
    omega = p.omega_bar / (p.omega_bar + (1.0 - p.omega_bar) * np.exp(-x[:, 0]))
    output = output_b * price_b**p.epsilon / omega
    output_0 = (1.0 - omega) * price_0**(-p.epsilon) * output
    labor = labor_b + output_0 / p.a0 + q / p.al
    index = ((1.0 - omega) * price_0**(1.0 - p.epsilon)
             + omega * price_b**(1.0 - p.epsilon) - 1.0)
    supply = w - p.labor_weight * labor**p.labor_elasticity_power * y[:, 7]**p.gamma[0]
    common_value = share * price_b * output_b / use
    queue = y[:, 18] - m.pref + p.beta * a * m.pickup_r / m.late * common_value

    uses = y[:, 7:11].sum(axis=1) + p.storage_linear * prepared + dispatch_bill + fee
    for name in ("cq", "cj", "ac", "storage", "adjustment", "extra"):
        uses += z[name]
    resource = output - uses
    bond_sum = (price_0 * output_0 + revenue - uses) / bond
    checks = {
        "leaf_buyer_book": peak(z["buyer_open"] - opening, z["buyer_stock"] - stock,
                                z["buyer_use"] - use, z["pool_use"] - use, z["buyer_fee"] - fee,
                                np.minimum(opening, 0.0), np.minimum(stock, 0.0)),
        "leaf_buyer_inputs": peak(z["ds"] - received, z["picked"] - picked,
                                  z["flex_price"] - flex_price, z["dispatch_bill"] - dispatch_bill),
        "leaf_buyer_value": peak(z["pool_marginal_f"] - common_value,
                                 z["pool_marginal_l"] - common_value,
                                 common_value - flex_price),
        "leaf_buyer_technology": peak(z["yb"] - output_b, z["pb"] - price_b,
                                      z["nd"] - labor_b, z["y0"] - output_0,
                                      z["output"] - output, z["nw"] - labor,
                                      z["queue_shadow"] - queue),
        "leaf_resources": peak(resource, bond_sum, ledger["acc"],
                               resource - ledger["errors"]["E38.final_resources_redundant_audit"]),
    }
    return np.column_stack((index, supply, bond_sum)), checks


def leaf(t, x, v, z=None):
    """Audit 32 inherited terminal rows plus one zero end-stock row."""
    core, m = t.core, t.m
    n = len(x)
    require(m is core.m and t.pool.core is core and t.pool.alpha == 1.0
            and (t.ns, t.nu, core.ns, core.nu) == (28, 33, 27, 32)
            and core.closure == "worker" and core.consumption == 9 and m.npositive == 24
            and np.array_equal(core.fixed, np.delete(np.arange(26), [3, 4, 7]))
            and 3 + list(core.fixed).index(9) == 9, "Original worker control order")
    require(n > 0 and x.shape == (n, 28) and v.shape == (n, 33)
            and all(np.isrealobj(a) and np.isfinite(a).all() for a in (x, v)),
            "Finite real states and terminal controls")
    z = t.allocation(x, v) if z is None else z
    for name in ("buyer_open", "buyer_stock", "buyer_use", "buyer_fee",
                 "pool_use", "pool_marginal_f", "pool_marginal_l"):
        value = np.asarray(z.get(name))
        require(value.shape == (n,) and value.dtype.kind == "f" and np.isfinite(value).all(),
                "Independent buyer terminal ledger shape: " + name)

    state = x[:, :27]
    y = m.positive_anchor * np.exp(v[:, :24])
    dual = v[:, 26:32] * m.c0.spot
    target = production.target(core, state, y[:, 4])
    target_q = m.positive_anchor[0] * np.exp(target[:, 0])
    target_a = m.positive_anchor[19:22] * np.exp(target[:, 19:22])
    physical_q = y[:, 0]
    actual = production.marginal(m, state, y, physical_q, y[:, 19:22], dual)
    goal = production.marginal(m, state, y, target_q, target_a, np.zeros_like(dual))
    curvature = m.k + m.p.adjustment_q * (1.0 + m.p.beta)
    qerr = (actual["mc"] + actual["credit"] + curvature * physical_q
            - (goal["mc"] + goal["credit"] + curvature * target_q))
    aerr = actual["entry"] - goal["entry"]
    desired = np.column_stack((target, np.broadcast_to(core.h[:2], (n, 2))))
    delta = v[:, :26] - desired
    delta[:, 0] = qerr / m.c0.spot
    delta[:, 19:22] = aerr / m.marginal_scale
    delta[:, 9], errors = credit.terminal(m, z, target[:, 9], accounts.capacity(m, x, z))
    gap = delta[:, 17].copy()
    delta[:, 17] = np.minimum(gap, z["inv"] / m.qref)
    edge, inv = credit.stock.projected(target[:, 17], m.positive_anchor[17], m.qref)

    raw, scaled = (t.residual(x, v, scaled=s) for s in (False, True))
    require(all(a.shape == (n, 33) and np.isrealobj(a) and np.isfinite(a).all()
                for a in (raw, scaled)), "All raw and scaled buyer terminal rows")
    stock = m.qref * v[:, 32]
    clear, physical = _static(m, x, y, stock, z, accounts.detail(t, x, z))
    units = np.array([1.0, m.c0.wage, m.c0.output])
    slots = m.c0.q * np.r_[m.shares - m.ded * m.mix, m.ded * m.mix]
    cells = np.minimum(actual["gap"] / slots, dual / m.c0.spot)
    fixed = delta[:, core.fixed]
    reported = np.column_stack((clear, fixed, cells, stock))
    normalized = np.column_stack((clear / units, fixed, cells, v[:, 32]))
    errors.update(physical)
    errors.update(
        leaf_inventory=credit.stock.validity(z["inv"], gap),
        leaf_target=peak(z["inv"] - inv, v[:, 17] - np.maximum(target[:, 17], edge)),
        leaf_holdings=peak(z["h"] - core.h),
        leaf_fixed=peak(fixed),
        leaf_row=peak(raw[:, 9] - delta[:, 9], scaled[:, 9] - delta[:, 9]),
        leaf_raw=peak(raw, reported),
        leaf_scaled=peak(scaled, normalized),
        leaf_match=peak(raw - reported, scaled - normalized),
        leaf_quantity=peak(qerr),
        leaf_quantity_scaled=peak(delta[:, 0]),
        leaf_activity=peak(aerr),
        leaf_activity_scaled=peak(delta[:, 19:22]),
        leaf_balance=peak(actual["bill"], goal["bill"]),
        leaf_fee=peak(z["fee"] - actual["gross"], z["fee"] - m.share * z["U"] - actual["net"]),
        leaf_cells=credit.stock.validity(actual["gap"], dual),
        leaf_buyer_terminal=peak(stock, v[:, 32]),
    )
    require(all(np.isfinite(e) and e >= 0.0 for e in errors.values()),
            "Finite nonnegative terminal evidence")
    return errors

"""Independent terminal audit for the #772 buyer inventory extension."""
from pathlib import Path

import numpy as np

from . import dispatch_buffer_accounts as accounts, dispatch_leaf as original
from .record import require


credit, production, peak = original.credit, original.production, original.peak
FILES = list(dict.fromkeys([*original.FILES, *accounts.FILES, Path(__file__).resolve()]))


def _static(m, x, y, stock, z, ledger):
    """Rebuild the physical, resource and three static equilibrium rows."""
    p = m.p
    output, wage, spot, bond = y[:, 0], y[:, 3], y[:, 4], y[:, 6]
    last_order, due = x[:, 5], x[:, 19]
    old_order = (due-(1.-m.late)*last_order)/m.late
    held = m.pickup_r*last_order
    picked = due-held+p.inventory_survival*m.pickup_r*old_order
    prepared = m.e*((1.-m.late)*y[:, 2]+m.late*last_order)/p.inventory_survival
    seller_stock = y[:, 17]-m.qref
    shipment = output+p.inventory_survival*x[:, 18]-seller_stock-prepared-(1.-m.e)*due
    excess = np.maximum(shipment-m.c0.flexible, 0.)
    flex_price = spot+m.flex_k*excess
    opening = x[:, 27]
    use = p.inventory_survival*opening+shipment-stock
    require(min(picked.min(), shipment.min(), use.min(), wage.min(), bond.min(),
                flex_price.min()) > 0., 'Positive terminal inputs and prices')
    fee = p.storage_linear*stock+.5*p.storage_quadratic*stock**2
    dispatch_bill = p.storage_linear*held+.5*m.flex_k*excess**2

    turnover = flex_price*use/p.alpha_s
    labor_b = p.labor_share*turnover/wage
    volume_b = p.ab*p.fixed_factor**p.phi*labor_b**p.labor_share*use**p.alpha_s*picked**p.alpha_c
    price_b = turnover/volume_b
    price_0 = wage/p.a0
    omega = p.omega_bar/(p.omega_bar+(1.-p.omega_bar)*np.exp(-x[:, 0]))
    final_output = volume_b*price_b**p.epsilon/omega
    volume_0 = (1.-omega)*price_0**(-p.epsilon)*final_output
    labor = labor_b+volume_0/p.a0+output/p.al
    index = (1.-omega)*price_0**(1.-p.epsilon)+omega*price_b**(1.-p.epsilon)-1.
    supply = wage-p.labor_weight*labor**p.labor_elasticity_power*y[:, 7]**p.gamma[0]

    uses = y[:, 7:11].sum(1)+p.storage_linear*prepared+dispatch_bill+fee
    for name in ('cq', 'cj', 'ac', 'storage', 'adjustment', 'extra'):
        uses += z[name]
    resource = final_output-uses
    bond_sum = (price_0*volume_0+turnover-uses)/bond
    rows = np.column_stack((index, supply, bond_sum))
    checks = dict(
        leaf_buyer_book=peak(z['buyer_open']-opening, z['buyer_stock']-stock,
                             z['buyer_use']-use, z['buyer_fee']-fee,
                             np.minimum(opening, 0.), np.minimum(stock, 0.)),
        leaf_buyer_inputs=peak(z['ds']-shipment, z['picked']-picked,
                               z['flex_price']-flex_price, z['dispatch_bill']-dispatch_bill),
        leaf_buyer_technology=peak(z['yb']-volume_b, z['pb']-price_b, z['nd']-labor_b,
                                   z['y0']-volume_0, z['output']-final_output, z['nw']-labor),
        leaf_resources=peak(resource, bond_sum, ledger['acc'],
                            resource-ledger['errors']['E38.final_resources_redundant_audit']),
    )
    return rows, checks


def leaf(t, x, v, z=None):
    """Audit the inherited worker leaf and the zero buyer-stock terminal row."""
    core = t.core
    m = core.m
    require(core.closure == 'worker' and m.npositive == 24 and core.nu == 32 and t.nu == 33
            and np.array_equal(core.fixed, np.delete(np.arange(26), [3, 4, 7]))
            and 3+list(core.fixed).index(9) == 9, 'Original worker control order')
    require(x.ndim == v.ndim == 2 and x.shape == (len(v), 28)
            and v.shape == (len(x), 33) and len(x) > 0
            and all(np.isrealobj(a) and np.isfinite(a).all() for a in (x, v)),
            'Finite real buyer-inventory terminal controls')
    z = t.allocation(x, v) if z is None else z
    state = x[:, :27]
    y = m.positive_anchor*np.exp(v[:, :24])
    dual = v[:, 26:32]*m.c0.spot
    target = production.target(core, state, y[:, 4])
    q = y[:, 0]
    target_q = m.positive_anchor[0]*np.exp(target[:, 0])
    target_a = m.positive_anchor[19:22]*np.exp(target[:, 19:22])
    actual = production.marginal(m, state, y, q, y[:, 19:22], dual)
    goal = production.marginal(m, state, y, target_q, target_a, np.zeros_like(dual))
    curvature = m.k+m.p.adjustment_q*(1.+m.p.beta)
    qerr = (actual['mc']+actual['credit']+curvature*q)-(goal['mc']+goal['credit']+curvature*target_q)
    aerr = actual['entry']-goal['entry']
    desired = np.column_stack((target, np.broadcast_to(core.h[:2], (len(x), 2))))
    delta = v[:, :26]-desired
    delta[:, 0] = qerr/m.c0.spot
    delta[:, 19:22] = aerr/m.marginal_scale
    delta[:, 9], errors = credit.terminal(m, z, target[:, 9], accounts.capacity(m, x, z))
    gap = delta[:, 17].copy()
    delta[:, 17] = np.minimum(gap, z['inv']/m.qref)
    edge, inv = credit.stock.projected(target[:, 17], m.positive_anchor[17], m.qref)

    raw = t.residual(x, v, scaled=False)
    scaled = t.residual(x, v, scaled=True)
    require(all(a.shape == v.shape and np.isrealobj(a) and np.isfinite(a).all()
                for a in (raw, scaled)), 'Finite raw and scaled buyer-inventory leaf rows')
    stock = m.qref*v[:, 32]
    clear, physical = _static(m, x, y, stock, z, accounts.detail(t, x, z))
    units = np.array([1., m.c0.wage, m.c0.output])
    slots = m.c0.q*np.r_[m.shares-m.ded*m.mix, m.ded*m.mix]
    cells = np.minimum(actual['gap']/slots, dual/m.c0.spot)
    fixed = delta[:, core.fixed]
    reported = np.column_stack((clear, fixed, cells, stock))
    normalized = np.column_stack((clear/units, fixed, cells, v[:, 32]))
    errors.update(physical)
    errors.update(leaf_inventory=credit.stock.validity(z['inv'], gap),
                  leaf_target=peak(z['inv']-inv, v[:, 17]-np.maximum(target[:, 17], edge)),
                  leaf_holdings=peak(z['h']-core.h), leaf_fixed=peak(fixed),
                  leaf_row=peak(raw[:, 9]-delta[:, 9], scaled[:, 9]-delta[:, 9]),
                  leaf_raw=peak(raw, reported), leaf_scaled=peak(scaled, normalized),
                  leaf_match=peak(raw-reported, scaled-normalized),
                  leaf_quantity=peak(qerr), leaf_quantity_scaled=peak(delta[:, 0]),
                  leaf_activity=peak(aerr), leaf_activity_scaled=peak(delta[:, 19:22]),
                  leaf_balance=peak(actual['bill'], goal['bill']),
                  leaf_fee=peak(z['fee']-actual['gross'], z['fee']-m.share*z['U']-actual['net']),
                  leaf_cells=credit.stock.validity(actual['gap'], dual),
                  leaf_buyer_terminal=peak(stock, v[:, 32]))
    require(all(np.isfinite(error) and error >= 0. for error in errors.values()),
            'Finite nonnegative terminal evidence')
    return errors

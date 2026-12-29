"""#803. Independent same-grade input accounting on the native dispatch tree.

Only controls() requests an allocation. No model residual is used. The #606
ledger reconstructs plant costs, invoices, four budgets and final resources
from dated cohorts, physical decisions and positions. Pooling changes none
of those bills. Only the technology, flexible FOC and shadow offset change.
"""
from pathlib import Path

import numpy as np

from . import dispatch_accounts as old, live_worker_verify as worker
from .record import ROOT, require

FILES = list(dict.fromkeys([*old.FILES, *worker.FILES, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_pool_accounts.py']))
credit, peak, capacity = old.credit, old.peak, old.capacity
REPLACED = ('tech', 'flex', 'queue_shadow')


def _tree(t):
    core = t.core
    require(core.m is t.m and (core.ns, core.nu) == (t.ns, t.nu) == (27, 32)
            and not core.extra and core.mode == 'near' and core.m.npositive == 24
            and 0. <= t.alpha <= 1., 'Original near-limit dispatch system and admissible share')
    return core


def _inputs(t, f, L, sales):
    """Recover technical use and marginal values from the two input elasticities."""
    p, a = t.m.p, t.alpha
    s, c = p.alpha_s, p.alpha_c
    G = f + L
    require(min(s, c, f.min(), L.min(), sales.min()) > 0., 'Interior uses and turnover')
    # Geometric interpolation of the two technologies. Effective pooled
    # inputs are allocated in the two shares that maximize fixed-dose output.
    split = s/(s+c)
    sf = f**(1.-a) * (split*G)**a
    cl = L**(1.-a) * ((1.-split)*G)**a
    scale = sf**s * cl**c
    pooled = a*(s+c)*sales/G
    return scale, (1.-a)*s*sales/f + pooled, (1.-a)*c*sales/L + pooled


def detail(t, x, z):
    """Nodewise physical, technology, E33 W/I/D/F and E38 checks, including leaves."""
    core = _tree(t)
    m, p = t.m, t.m.p
    require(len(x) > 0 and x.shape == (len(x), 27), 'Original stock coordinates')
    book = old.detail(core, x, z)
    errors = dict(book['errors'])
    for key in ('pool_use', 'pool_marginal_f', 'pool_marginal_l'):
        v = np.asarray(z.get(key))
        require(v.shape == (len(x),) and v.dtype.kind == 'f' and np.isfinite(v).all(),
                'One finite pooled value per node for '+key)
    _, L, _, _, price, _ = old._terms(m, x, z)
    f, sales = z['ds'], z['pb']*z['yb']
    scale, mf, ml = _inputs(t, f, L, sales)
    rows = dict(tech=z['yb']-p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share*scale,
                flex=f*(price-mf),
                queue_shadow=z['queue_shadow']-z['shadow_due']
                -p.beta*p.inventory_survival*m.pickup_r/m.late*ml)
    require(tuple(rows) == REPLACED and set(rows) <= errors.keys(), 'Only pooled static rows')
    errors.update(rows)
    errors.update(pool_use=z['pool_use']-f-L, pool_gate=z['pool_use']-z['gate_out'],
                  pool_marginal_f=z['pool_marginal_f']-mf,
                  pool_marginal_l=z['pool_marginal_l']-ml, pool_price=price-mf,
                  pool_elasticity=f*z['pool_marginal_f']+L*z['pool_marginal_l']
                  -(p.alpha_s+p.alpha_c)*sales)
    acc = np.maximum.reduce([np.abs(v) for v in errors.values()])
    strict = dict(book['dispatch_margins'], pool_use=z['pool_use'],
                  pool_marginal_f=z['pool_marginal_f'], pool_marginal_l=z['pool_marginal_l'])
    require(np.isfinite(acc).all(), 'Finite pooled accounts')
    return dict(book, errors=errors, acc=acc, dispatch_margins=strict)


def controls(t, x, v):
    """#606 six outputs with the independently reconstructed pooled ledger."""
    core = _tree(t)
    m = t.m
    require(len(x) > 0 and x.shape == (len(x), 27) and v.shape == (len(x), 32)
            and all(np.isrealobj(y) and np.isfinite(y).all() for y in (x, v)),
            'Real states and controls')
    z = t.allocation(x, v)
    book = detail(t, x, z)
    strict = dict(book['margins'])
    signed, inv, room = (strict.pop(k) for k in ('urgency', 'inv', 'debt_D'))
    limit = capacity(m, x, z)
    charges = old._terms(m, x, z)[-1]
    errors, margin, wealth, pay = credit.risk.cash(core, x, dict(z, ac=z['ac']+charges))
    h = np.column_stack([v[:, 24:26], -v[:, 24:26].sum(1)])
    rush = z['hurry']
    early = m.e*((1.-m.late)*z['c']+m.late*x[:, 5])/m.p.inventory_survival
    errors.update(
        volume=peak(np.maximum(abs(h)-core.volume, 0.)),
        debt_floor=peak(np.minimum(room, 0.), room-credit.slack(m, z)),
        debt_inherited=peak(np.minimum(x[:, 11:14]-np.asarray(m.p.debt_floors), 0.)),
        credit_cash=peak(limit-z['consumption'][:, 2]-z['bond_price']*room),
        ledger=peak(book['acc']), position_columns=peak(z['h']-h),
        capacity=peak(np.minimum(z['space'], z['mult']), z['space']*z['mult'],
                      z['mult']-v[:, 26:32]*m.c0.spot),
        gross=peak(inv+m.qref-m.positive_anchor[17]*np.exp(v[:, 17])),
        protected=peak(z['physical']-inv-early, z['client']+z['earmarked']-early),
        urgency=peak(signed-credit.base.urgency(m, x, z)),
        rush=peak(rush-np.maximum(signed, 0.), np.minimum(rush, rush-signed),
                  rush*(rush-signed), z['U']-m.u*rush),
        no_charge=peak(np.where(signed <= 0., rush, 0.), np.where(signed <= 0., z['U'], 0.)),
        shadow_control=peak(z['shadow_due']+m.pref-m.positive_anchor[18]*np.exp(v[:, 18])))
    low = dict(collateral=float(margin.min()), wealth=float(wealth.min()),
               strict=float(np.minimum.reduce(list(strict.values())).min()),
               consumption_cap=float(limit.min()),
               dispatch_strict=float(np.minimum.reduce(list(book['dispatch_margins'].values())).min()))
    return z, errors, low, pay, margin, signed


def update_strict(t, x, z, low):
    return worker.update_strict(_tree(t), x, z, low)


def dynamic(t, x, z, future):
    """Order and queue errors and the *unprojected* seller gradient in level units.

    Future layers are parent-major, flat or grouped. Each physical successor
    has two collateral signs. Use their actual probabilities before averaging.
    """
    core = _tree(t)
    m, p, n = t.m, t.m.p, len(x)
    require(n > 0 and x.shape == (n, 27) and np.isrealobj(x) and np.isfinite(x).all(),
            'Finite predecessor states')
    cons = np.asarray(future['consumption'])
    d = cons.size//(n*4)
    require(d in (8, 16) and cons.shape in ((n*d, 4), (n, d, 4))
            and z['consumption'].shape == (n, 4), 'Eight or sixteen successors per node')
    prob = np.asarray(m.prob if d == 16 else core.prob)
    require(prob.shape == (d,) and np.all(prob > 0.) and abs(prob.sum()-1.) < 1.e-13
            and np.all(cons > 0.) and np.all(z['consumption'] > 0.),
            'Positive physical probabilities and consumptions')

    def child(key):
        v = np.asarray(future[key])
        require(v.shape in ((n*d,), (n, d)) and np.isrealobj(v) and np.isfinite(v).all(),
                'Successor scalar '+key)
        return v.reshape(n, d)

    def kernel(i):
        return prob*p.beta*(z['consumption'][:, None, i]/cons.reshape(n, d, 4)[:, :, i])**p.gamma[i]

    a, l, r = p.inventory_survival, m.late, m.pickup_r
    c, lag, I = z['c'], x[:, 5], z['inv']
    due = (1.-l)*c+l*lag
    L = (due-r*c+a*r*lag)[:, None]
    _, _, value = _inputs(t, child('ds'), L, child('pb')*child('yb'))
    # Holding next due fixed shifts physical pickup by -(r+(1-l)*a*r/l).
    # Only the newly held lot incurs a current custody charge.
    point = child('spot')+m.tau*child('charge')
    buyer = kernel(2)
    pickup_shift = a*r/l
    benefit = (1.+pickup_shift)*value-(1.-m.e)*point
    cost = ((r+(1.-l)*pickup_shift)*value + r*p.storage_linear
            - l*child('queue_shadow') - p.adjustment_c*(child('c')-c[:, None]))
    order = p.adjustment_c*(c-lag)-(1.-l)*z['queue_shadow']+(buyer*cost).sum(1)

    def urgency(incoming, booked, flex):
        return m.u*np.maximum(m.share*((1.-m.e)*booked+flex)-a*incoming, 0.)

    U = urgency(x[:, 18], x[:, 19], z['ds'])
    U1 = urgency(I[:, None], due[:, None], child('ds'))
    advance = z['spot'] + m.tau*z['charge'] - m.share*U + p.storage_linear
    queue = z['queue_shadow'] + m.e*advance/a - (buyer*benefit).sum(1)
    # Stock adjustment uses the change before applying physical loss.
    k = m.factor*m.c0.spot/m.c0.q
    mc = z['spot']-m.share*U+p.storage_linear+p.storage_quadratic*I+k*(I-x[:, 18])
    savings = a*(child('spot')+(1.-m.share)*U1) + k*(child('inv')-I[:, None])
    carry = mc-(kernel(1)*savings).sum(1)
    rows = dict(E05=order, E20=queue, E18=carry)
    require(all(y.shape == (n,) and np.isfinite(y).all() for y in rows.values()),
            'Finite dynamic rows')
    return rows


def dynamic_errors(t, x, z, future):
    """Raw and scaled maxima. A positive gradient is allowed at zero free stock."""
    m = t.m
    rows = dynamic(t, x, z, future)
    i, g = z['inv'], rows['E18']
    require(min(m.qref, m.pref, m.c0.spot) > 0., 'Positive native scales')
    raw = np.where(i/m.qref < g/m.pref, i, g)
    return dict(E05=peak(rows['E05']), E20=peak(rows['E20']),
                E05_scaled=peak(rows['E05']/m.c0.spot), E20_scaled=peak(rows['E20']/m.pref),
                E18=peak(np.minimum(i, g)), E18_scaled=peak(np.minimum(i/m.qref, g/m.pref)),
                E18_raw=peak(raw), E18_nonnegative=peak(np.minimum(i, 0.), np.minimum(g, 0.)),
                E18_product=peak(i*g))

"""Reopen the full #607 transition and finance kernel on a deferral forest.

Each pair of adjacent rows follows the lowest and highest collateral histories.
Only the positive representative is stored. Collateral enters the feasibility
test monotonically and is the sole allocation field allowed to vary in a pair.
"""
from itertools import product
from pathlib import Path

import numpy as np

from . import dispatch_defer_book as book, dispatch_screen as screen
from .record import require


FILES = list(dict.fromkeys([*screen.FILES, *book.FILES, Path(__file__).resolve()]))
peak, combine = screen.peak, screen.combine
BATCH = 40
LEAF_BATCH = 384


def _real(a, shape):
    require(isinstance(a, np.ndarray) and a.shape == shape and a.dtype.kind in 'fiu'
            and np.isfinite(a).all(), 'Complete real signed forest arrays')
    return a


def _layout(problem, X, V):
    require(len(X) == len(V) in (3, 4) and len(X[0]) in (8, 64),
            'Two or three transitions from the complete target layer')
    n = len(X[0])
    for j, (x, v) in enumerate(zip(X, V, strict=True)):
        _real(x, (n*8**j, 27+int(j == 1)))
        _real(v, (n*8**j, 32+int(j == 0)))
    _real(problem.lower, (n, 27))
    t = problem.inner
    m = t.m
    require(t.mode in ('near', 'free') and not t.extra and m.nu == 26 and t.nu == 32
            and m.ns == t.ns == 27 and m.npositive == 24 and t.lam == 1.
            and np.array_equal(m.eps, np.array(list(product((-1., 1.), repeat=4))))
            and np.array_equal(m.prob, np.full(16, 1./16)) and np.array_equal(t.prob, np.full(8, .125))
            and m.p.shock_persistence[3] >= 0. and m.p.shock_scales[3] > 0.
            and m.p.collateral_bar > 0., 'Original signed support and monotone collateral rule')


def _pair(m, x, z):
    """Check both isolated twins and the two recursive endpoints."""
    require(all(isinstance(a, np.ndarray) and a.ndim and len(a) == len(x)
                and a.dtype.kind in 'fiu' and np.isfinite(a).all() for a in z.values()),
            'Finite row-wise allocations on both signs')
    kappa = m.p.collateral_bar*np.exp(x[:, 3])
    room = z['bond_price']*z['next_bonds'][:, 3]-kappa*z['spot']*abs(z['h'][:, 2])
    return peak(*(a[::2]-a[1::2] for k, a in z.items() if k != 'collateral'),
                np.maximum(0., room[1::2]-room[::2]), z['collateral']-kappa,
                np.maximum(0., x[::2, 3]-x[1::2, 3]))


def _controls(t, x, v, z):
    """The #605 control columns remain 0..31 even on the extended root."""
    m = t.m
    s = x[:, :27]
    errors, low = book.audit(t, s, z)
    h = np.column_stack((v[:, 24:26], -v[:, 24:26].sum(1)))
    move = v[:, 32]*m.qref if v.shape[1] == 33 else 0.
    carried = x[:, 27] if x.shape[1] == 28 else 0.
    early = m.e*((1.-m.late)*z['c']+m.late*s[:, 5])/m.p.inventory_survival
    signed = screen.credit.base.urgency(m, s, z)
    r = z['hurry']
    combine(errors, dict(
        pair=_pair(m, x, z), transition=peak(z['defer']-move, z['backlog']-carried),
        position_columns=peak(z['h']-h),
        capacity=peak(np.minimum(z['space'], z['mult']), z['space']*z['mult'],
                      z['mult']-v[:, 26:32]*m.c0.spot),
        gross=peak(z['inv']+m.qref-m.positive_anchor[17]*np.exp(v[:, 17])),
        protected=peak(z['physical']-z['inv']-early, z['client']+z['earmarked']-early),
        urgency=peak(signed-(m.share*(z['ds']+(1.-m.e)*s[:, 19]+carried-move)-m.loss*s[:, 18])),
        rush=peak(r-np.maximum(signed, 0.), np.minimum(r, r-signed), r*(r-signed), z['U']-m.u*r),
        no_charge=peak(np.where(signed <= 0., r, 0.), np.where(signed <= 0., z['U'], 0.)),
        shadow_control=peak(z['shadow_due']+m.pref-m.positive_anchor[18]*np.exp(v[:, 18]))))
    return errors, low


def _orders(m, x, z, f):
    """The #605 order and due derivatives hold the deferral quantity fixed."""
    p, r, l, a = m.p, m.pickup_r, m.late, m.loss
    errors = {}

    def terms(row, c1, c2):
        due = (1.-l)*c1+l*c2
        picked = due+row['backlog']-row['defer']-r*c1+a*r*c2
        cons = row['consumption'][..., 2]
        require(min(picked.min(), cons.min(), row['ds'].min()) > 0.,
                'Positive dated pickup, consumption and flexible input')
        unit = p.alpha_c*row['pb']*row['yb']/picked
        point = row['spot']+m.tau*row['charge']
        advance = point-m.share*row['U']+p.storage_linear
        shadow = row['shadow_due']+p.beta*a*r*unit/l
        excess = np.maximum(row['ds']-m.c0.flexible, 0.)
        price = row['spot']+m.flex_k*excess
        bill = p.storage_linear*r*c1+.5*m.flex_k*excess**2
        combine(errors, dict(
            dispatch_pickup=peak(row['due']-due, row['picked']-picked, row['held']-r*c1,
                                 row['held_old']-r*c2),
            dispatch_prices=peak(row['point_price']-point, row['advance_price']-advance,
                                 row['flex_price']-price),
            dispatch_costs=peak(row['dispatch_bill']-bill, row['ac']-.5*p.adjustment_c*(row['c']-c1)**2),
            dispatch_shadow=peak(row['queue_shadow']-shadow),
            dispatch_flex=peak(p.alpha_s*row['pb']*row['yb']/row['ds']-price)))
        return cons, unit, point, advance, shadow

    c, c1 = z['c'], x[:, 5]
    now, _, _, advance, shadow = terms(z, c1, (x[:, 19]-(1.-l)*c1)/l)
    later, unit, point, _, future_shadow = terms(f, c[:, None], c1[:, None])
    discount = p.beta*(now[:, None]/later)**p.gamma[2]
    # A unit increase in next due shifts 1/l older orders at fixed current c.
    older = a*r/l
    value = (1.+older)*unit-(1.-m.e)*point
    queue = shadow+m.e*advance/a-np.mean(discount*value, axis=1)
    cost = (r+(1.-l)*older)*unit+r*p.storage_linear
    saving = p.adjustment_c*(f['c']-c[:, None])+l*future_shadow
    order = p.adjustment_c*(c-c1)-(1.-l)*shadow+np.mean(discount*(cost-saving), axis=1)
    return order, queue, errors


def _equations(problem, x, z, y, f, width):
    """Rebuild the legacy 32 rows and compare the two submitted kernels."""
    t, n = problem.inner, len(x)
    m = t.m
    risk, credit = screen.risk, screen.credit
    values, wedge, discount = risk.pricing(m.p, z, f)
    compact = {k: a[1::2] for k, a in f.items()}
    full = {k: a.reshape(n, 16, *a.shape[1:]) for k, a in f.items()}
    eta, debt_raw, debt_scaled, complement = credit.debt(m, z, f)
    bond = z['bond_price'][:, None]-discount.sum(1)
    worker = m.p.beta*(z['consumption'][:, 0, None]/f['consumption'][:, 0].reshape(n, 16))**m.p.gamma[0]
    errors = dict(dynamic_complement=complement,
                  bond_foc=peak(bond[:, [0, 2]], bond[:, 1]-eta, z['bond_price']-worker.mean(1)),
                  valuation=peak(values-risk.src.values(m, z, compact), values-risk.src.values(m, z, f)))
    if t.mode == 'near':
        prices, position = risk.intervals(z['h'], values, z['forward'], t.volume, t.unit)
        combine(errors, position)
    else:
        errors['free_futures'] = peak(wedge, values-z['forward'][:, None])
    delta, checks = credit.base.carry(t, x[:, :27], z, y[:, :27], f, wedge, discount)
    combine(errors, checks)
    normalized, raw = screen.stock.kkt(z['inv'], delta, m.qref, m.pref)
    space = z['space']/(np.r_[m.other, m.ded*m.mix]*m.c0.q)
    capacity = np.minimum(z['mult']/m.c0.spot, space)
    order, queue, checks = _orders(m, x, z, full)
    combine(errors, checks)
    for scaled, label in ((False, 'raw'), (True, 'scaled')):
        eq = m.conditions(x[:, :27], z, full, scaled, m.prob).reshape(n, 26)
        combine(errors, dict(dispatch_order=peak(eq[:, 5]-order/(m.c0.spot if scaled else 1.)),
                             dispatch_queue=peak(eq[:, 20]-queue/(m.pref if scaled else 1.))))
        errors['stock_derivative_'+label] = peak(eq[:, 19]-delta/(m.pref if scaled else 1.))
        errors['e35_'+label] = peak(eq[:, 8]-eta/(m.p.beta if scaled else 1.))
        eq[:, 8] = debt_scaled if scaled else debt_raw
        eq[:, 19] = normalized if scaled else raw
        if t.mode == 'near':
            eq[:, 10:13] = prices/np.array([m.c0.spot, m.c0.q, m.c0.q]) if scaled else prices
        rebuilt = np.column_stack((eq, capacity))
        actual = _real(problem.equations(x, z, f, scaled, full=True), (n, width))
        folded = _real(problem.equations(x, z, compact, scaled, full=False), (n, width))
        errors['twins_'+label] = peak(actual-folded)
        errors['fold_'+label] = peak(actual[:, :32]-rebuilt, folded[:, :32]-rebuilt)
        errors[label] = peak(actual, folded, rebuilt)
    return errors


def _children(problem, x, v, z, saved, choices):
    t, n = problem.inner, len(x)
    m = t.m
    s = x[:, :27]
    y = _real(screen.timed.transition(t, s, z), (n, 16, 27))
    state_error = peak(y-_real(m.successors(s, z), y.shape))
    if v.shape[1] == 33:
        carried = np.broadcast_to((v[:, 32]*m.qref)[:, None, None], (n, 16, 1))
        y = np.concatenate((y, carried), axis=2)
    kept = y[:, 1::2]
    # Child choices are in parent-major order, first duplicating each
    # collateral innovation, then each complete kernel for its two parents.
    policy = np.repeat(np.repeat(choices, 2, axis=0).reshape(-1, 16, 32), 2, axis=0).reshape(-1, 32)
    future = y.reshape(-1, y.shape[2])
    f = problem.allocation(future, policy)
    old = np.column_stack((future[:, 14:16], -future[:, 14:16].sum(1)))
    payoff = old*(f['spot']-future[:, 16])[:, None]
    delivered = f['spot'].reshape(n, 16)-z['forward'][:, None]
    errors = dict(
        transition=max(state_error, peak(kept-_real(problem.move(x, z), kept.shape),
                                         kept[1::2].reshape(saved.shape)-saved,
                                         f['backlog'].reshape(n, 16)-z['defer'][:, None],
                                         f['defer'], kept[:, :, 17]-z['planned'][:, None],
                                         f['held_old'].reshape(n, 16)-z['held'][:, None])),
        pair=_pair(m, future, f),
        transfer=peak(payoff.reshape(n, 16, 3)-z['h'][:, None, :]*delivered[:, :, None]),
        inherited=peak(y[:, :, 14:16]-z['h'][:, None, :2], y[:, :, 16]-z['forward'][:, None]),
        stock_link=peak(y[:, :, 18]-z['inv'][:, None]),
        queue=peak(kept[1::2, :, [0, 23, 24]]-saved.reshape(-1, 8, saved.shape[1])[:, :, [0, 23, 24]]),
        shock=peak((kept[:, :, 0]-kept[:, :, 23])/m.now-m.primitive[0]*m.eps[None, 1::2, 0],
                   screen.signed._innovation_error(m, s, kept[:, :, :27])))
    combine(errors, _equations(problem, x, z, future, f, v.shape[1]))
    following = np.stack((y[::2, ::2], y[1::2, 1::2]), axis=2).reshape(-1, y.shape[2])
    return errors, following


def audit(problem, X, V):
    """Audit each current endpoint and all 16 successor signs; no pooling.

    Initial states come from the caller's signed history. Terminal equations,
    specialized marginal conditions and the final verdict belong to the caller.
    """
    _layout(problem, X, V)
    roots, depth = len(X[0]), len(X)-1
    layer = np.stack((problem.lower, X[0]), axis=1).reshape(-1, 27)
    gap = X[0]-problem.lower
    p = problem.inner.m.p
    # The extreme histories diverge at the original opening and at each
    # intervening innovation up to and including the one-off target.
    periods = 2 if roots == 8 else 3
    distance = 2.*p.shock_scales[3]*sum(p.shock_persistence[3]**j for j in range(periods))
    maxima = dict(initial=peak(gap[:, :3], gap[:, 4:], gap[:, 3]-distance))
    minima = {}
    parents = edges = leaves = 0
    for j, controls in enumerate(V):
        if j < depth:
            nxt = np.empty((2*len(X[j+1]), X[j+1].shape[1]))
        width = LEAF_BATCH if j == depth else BATCH
        for start in range(0, len(controls), width):
            stop = min(start+width, len(controls))
            x, v = layer[2*start:2*stop], np.repeat(controls[start:stop], 2, axis=0)
            z = problem.allocation(x, v)
            errors, low = _controls(problem.inner, x, v, z)
            combine(maxima, errors)
            combine(minima, low, True)
            if j == depth:
                leaves += stop-start
                continue
            sub = slice(8*start, 8*stop)
            errors, following = _children(problem, x, v, z, X[j+1][sub], V[j+1][sub])
            nxt[16*start:16*stop] = following
            combine(maxima, errors)
            parents += stop-start
            edges += 16*len(x)
        if j < depth:
            layer = nxt
    require(leaves == roots*8**depth and parents == (leaves-roots)//7 and edges == 32*parents,
            'All signed dynamic parents and all outgoing edges')
    return maxima, minima, dict(roots=roots, depth=depth, parents=parents, signed_parents=2*parents,
                                edges=edges, leaves=leaves)

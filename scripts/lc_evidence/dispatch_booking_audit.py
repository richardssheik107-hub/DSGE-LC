"""#703. Independent signed audits of the original D tree plus a dated booking."""
from itertools import product
from pathlib import Path

import numpy as np

from . import dispatch_booking_cost as cost, dispatch_booking_identity as identity, dispatch_screen as screen
from .dispatch_screen import accounts, arrival, ck, combine, credit, leaf, model, old, peak, signed, timed
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_dispatch_booking_20261228.json'
FILES = list(dict.fromkeys([*screen.FILES, *cost.FILES, *identity.FILES, REG, Path(__file__).resolve()]))
ALIASES = dict(transition_plan='transition', shock_all='shock', paid_carry='transition',
               booking_link='transition', booking_raw='raw', booking_scaled='scaled')
SIGNS = np.array(list(product((-1., 1.), repeat=4)))


def _layout(t, X, V, key, j):
    m = t.m
    old.informed._index(key['sign'], range(1, 16, 2))
    require(type(j) is int and j in (1, 2) and key['layer'] == j and len(X) == len(V) == 5
            and (t.ix, t.mode, t.ns, t.nu, t.lam) == (1, 'near', 27, 32, 1.)
            and t.clock is m and not t.extra and t.closure == 'worker'
            and m.e == m.late == .25 and m.pickup_r == .09375 and m.flex_k == m.u
            and min(m.u, m.qref, m.pref) > 0. and m.title_excluded == 0.
            and np.array_equal(m.eps, SIGNS) and np.array_equal(m.prob, np.full(16, 1./16))
            and np.array_equal(t.prob, np.full(8, 1./8)), 'Original full BOTH tree and target layer')
    for i, (x, v) in enumerate(zip(X, V, strict=True)):
        for a, width in ((x, 27+int(i == j)), (v, 32+int(i == j-1))):
            require(a.shape == (8**i, width) and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
                    'Only one dated posting and one inherited booking')
    require(V[j-1][:, 32].min() > 0. and X[j][:, 27].min() > 0., 'Strictly positive booking')


def _allocation(t, x, v):
    if x.shape[1] == 28:
        with cost.installed(t, x[:, 27]):
            return t.allocation(x[:, :27], v)
    return t.allocation(x, v[:, :32])


def _rebuild(t, V, j):
    layers = [t.s[None].copy()]
    for i, v in enumerate(V[:-1]):
        x = layers[-1]
        z = _allocation(t, x, v)
        y = t.move(x[:, :27], z).reshape(-1, 27)
        if i+1 == j:
            y = np.column_stack((y, np.repeat(t.m.qref*v[:, 32], 8)))
        layers.append(y)
    return layers


def _delivery(t, x, z, v, h, errors, low):
    """Correct the affected #606 subtotals before combining any node maxima."""
    m = t.m
    delta = m.u*(z['ds']-h)
    charge = .5*m.u*(z['ds']-h)**2
    ledger = dict(accounts.detail(t, x, z)['errors'])
    ledger['flex'] += delta*z['ds']
    ledger['flex_price'] -= delta
    ledger['dispatch_bill'] -= charge
    ledger['E33.budget_D'] += charge
    ledger['bond_ledger'] += charge
    ledger['E38.final_resources_redundant_audit'] -= charge
    # Recheck the second E33 and aggregate-resource proof in cash units.
    # The incremental charge is real. It never enters the seller's invoice.
    bill = accounts._terms(m, x, z)[-1]+charge
    cash, *_ = credit.risk.cash(t, x, dict(z, ac=z['ac']+bill))
    limit = accounts.capacity(m, x, z)-charge
    room = credit.slack(m, z)
    errors.update(budget=cash['budget'], resources=cash['resources'], ledger=peak(*ledger.values()),
                  credit_cash=peak(limit-z['consumption'][:, 2]-z['bond_price']*room),
                  booking_identity=identity.check(t, x, z, v, h),
                  booking_link=peak(z['booked']-h))
    low.update(consumption_cap=float(limit.min()), booking_quantity=float(h.min()),
               booking_price=float(z['flex_price'].min()))


def _prices(m, z, prior):
    """The three #606 derivative checks whose static prices or costs changed."""
    p, ds = m.p, z['ds']
    gap = ds-z['booked'] if 'booked' in z else np.zeros_like(ds)
    excess = np.maximum(ds-m.c0.flexible, 0.)
    price = z['spot']+m.flex_k*excess+m.u*gap
    point = z['spot']+m.tau*z['charge']
    advance = point-m.share*z['U']+p.storage_linear
    bill = p.storage_linear*m.pickup_r*prior+.5*m.flex_k*excess**2+.5*m.u*gap**2
    return dict(dispatch_prices=peak(z['flex_price']-price, z['point_price']-point,
                                     z['advance_price']-advance),
                dispatch_costs=peak(z['dispatch_bill']-bill, z['ac']-.5*p.adjustment_c*(z['c']-prior)**2),
                dispatch_flex=peak(p.alpha_s*z['pb']*z['yb']/ds-price))


def _order(t, z, f, h, fixed=False):
    if fixed:
        raw = t.m.u*(h-t.m.c0.flexible)
        return dict(booking_raw=peak(raw), booking_scaled=peak(raw/t.m.pref), booking_twins=0.)
    full = identity.order(t.m, z, f, h, t.m.prob)
    compact = identity.order(t.m, z, {k: a[1::2] for k, a in f.items()}, h, t.prob)
    return dict(booking_raw=peak(full[0], compact[0]), booking_scaled=peak(full[1], compact[1]),
                booking_twins=peak(full[0]-compact[0], full[1]-compact[1]))


def _edge(t, x, v, z, states, choices, terminal, fixed):
    """Use the original 16-way E01–E40 audit and the unchanged terminal policy."""
    m = t.m
    core, children, u = x[:, :27], states[:, :27], choices[:, :32]
    if states.shape[1] == 28:
        h = m.qref*v[:, 32]
        pending = np.repeat(h, 16)
        future = timed.transition(t, core, z).reshape(-1, 27)
        policy = np.repeat(u, 2, axis=0)
        # #606 expands each allocation once per native sign. Only that
        # child allocation changes here, never the parent's cash accounts.
        with cost.installed(t, pending):
            errors, low = screen.parent(t, core, z, children, u, False)
            f = t.allocation(future, policy)
        _delivery(t, future, f, policy, pending, errors, low)
        combine(errors, _order(t, z, f, h, fixed))
        combine(errors, dict(booking_link=peak(states[:, 27]-np.repeat(h, 8))))
    else:
        errors, low = screen.parent(t, core, z, children, u, terminal)
        if x.shape[1] == 28:
            future = timed.transition(t, core, z).reshape(-1, 27)
            f = t.allocation(future, np.repeat(u, 2, axis=0))
    if 28 in (x.shape[1], states.shape[1]):
        # Keep the original conditional order and shadow rows, including
        # periods with one booked and one unbooked side of the edge.
        adjusted = _prices(m, z, core[:, 5])
        combine(adjusted, _prices(m, f, future[:, 5]))
        errors.update(adjusted)
    errors.update(transition_plan=peak(children[:, 17].reshape(-1, 8)-z['planned'][:, None]),
                  shock_all=signed._innovation_error(m, core, children))
    return errors, low


def _sign(t, layers, V, key, sign, j, link, fixed):
    m = t.m
    expected = signed._opening(t, key['cover'], sign)
    expected[[0, 23]] += key['delta'][0]
    expected[1] += key['delta'][1]
    expected[17] = key['ratio']*m.c0.q
    held = m.pickup_r*m.c0.commitment
    reserve = m.e*m.c0.commitment/m.loss
    expected[18] = key['cover']*m.c0.q-reserve-held
    start = layers[0][0]
    hi = dict(initial=peak(start-t.s, start-expected, start[18]+reserve+held-key['cover']*m.c0.q),
              booking_link=link)
    lo, margins, edges = {}, [], 0
    for i, (states, controls) in enumerate(zip(layers, V, strict=True)):
        core, policy = states[:, :27], controls[:, :32]
        if i == j:
            with cost.installed(t, states[:, 27]):
                row, = arrival.s.d.margins(t, [core], [policy])
        else:
            row, = arrival.s.d.margins(t, [core], [policy])
        margins.append(dict(row, month=i))
        width = 768 if i == 4 else 80
        for a in range(0, len(states), width):
            sl = slice(a, a+width)
            x, v = core[sl], policy[sl]
            if i == j:
                h = states[sl, 27]
                with cost.installed(t, h):
                    z, errors, low, *_ = accounts.controls(t, x, v)
                _delivery(t, x, z, v, h, errors, low)
            else:
                z, errors, low, *_ = accounts.controls(t, x, v)
            combine(hi, errors)
            combine(lo, low, True)
            if i == 4:
                combine(hi, leaf.leaf(t, x, v, z))
                continue
            sub = slice(8*a, 8*(a+width))
            errors, low = _edge(t, states[sl], controls[sl], z, layers[i+1][sub], V[i+1][sub], i == 3, fixed)
            combine(hi, errors)
            combine(lo, low, True)
            edges += 16*len(x)
    require(edges == 9360 and all(np.isfinite(list(q.values())).all() for q in (hi, lo)),
            'Finite audit and complete native successor coverage')
    failed = {k: v for k, v in hi.items() if v > ck.threshold(ALIASES.get(k, k))}
    bad = {k: v for k, v in lo.items() if v <= 0.}
    limit = max(hi[k] for k in ('raw', 'scaled', 'leaf_raw', 'leaf_scaled', 'booking_raw', 'booking_scaled'))
    passed = limit <= ck.threshold('raw') and not failed and not bad and not any(
        r['over'] or r['nonpositive'] for r in margins)
    return dict(sign=sign, branches=edges, limit=limit, passed=bool(passed), failed=failed,
                bad=bad, maxima=hi, minima=lo, margins=margins)


def verify(t, X, V, key, j, fixed=False):
    """Replay both signs. #705 fixes h and changes only the #703 booking condition."""
    require(type(fixed) is bool, 'Explicit fixed or endogenous appointment')
    _layout(t, X, V, key, j)
    saved, signs = t.s, []
    try:
        for sign in (key['sign'], key['sign']-1):
            t.s = model.opening(t.m, old.root(t, key['cover'], sign, key['ratio'], key['delta']))
            layers = _rebuild(t, V, j)
            for i, (x, y) in enumerate(zip(X, layers, strict=True)):
                gap = np.zeros_like(x)
                if sign != key['sign']:
                    gap[:, 3] = 2.*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**i
                arrival.rr.close(x-y, gap, arrival.b.K['state'])
            link = peak(X[j][:, 27]-np.repeat(t.m.qref*V[j-1][:, 32], 8))
            signs.append(_sign(t, layers, V, key, sign, j, link, fixed))
    finally:
        t.s = saved
    hi, lo = {}, {}
    for row in signs:
        combine(hi, row['maxima'])
        combine(lo, row['minima'], True)
    return dict(passed=all(r['passed'] for r in signs), limit=max(r['limit'] for r in signs),
                edges=sum(r['branches'] for r in signs), signs=signs, maxima=hi, minima=lo,
                failed=sorted(set().union(*(r['failed'] for r in signs))),
                bad=sorted(set().union(*(r['bad'] for r in signs))))

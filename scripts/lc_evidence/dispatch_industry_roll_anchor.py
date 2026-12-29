"""Mark the next near quote using the frozen D financial owner's pricing kernel."""
from pathlib import Path

import numpy as np

from . import dispatch_pair_inputs as pairs, dispatch_v2_reference as ref
from .record import ROOT, read, require


DAYS = tuple(pairs.DAYS)
TOL, IDENTITY = ref.T, ref.ROUND
FILES = list(dict.fromkeys([*ref.FILES, ref.PUBLIC, *pairs.FILES, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_roll_anchor.py']))


def _gap(*errors):
    require(all(np.isfinite(a).all() for a in errors), 'Finite rolling anchor check')
    return max(float(np.max(np.abs(a))) for a in errors)


def _price_fields(z):
    fields = (z['spot'], z['forward'], z['consumption'][:, 3])
    require(all(np.isfinite(a).all() and (a > 0.).all() for a in fields),
            'Positive real spot, near quote and financial consumption')
    return fields


def _weights(p, current, future, probability):
    n, b = len(current), len(probability)
    future = future.reshape(n, b)
    require(p.beta > 0. and p.gamma[3] > 0. and (probability > 0.).all()
            and np.isfinite(current).all() and np.isfinite(future).all()
            and (current > 0.).all() and (future > 0.).all(), 'Positive CRRA pricing arguments')
    mass = p.beta*(current[:, None]/future)**p.gamma[3]*probability
    require(np.isfinite(mass).all() and (mass > 0.).all(), 'Positive conditional pricing mass')
    return mass/mass.sum(1, keepdims=True)


def _finance(t, x, z):
    p = t.m.p
    h = z['h'][:, 2]
    coeff = p.collateral_bar*np.exp(x[:, 3])
    q = z['bond_price']
    room = t.volume-np.abs(h)
    slack = q*z['next_bonds'][:, 3]-coeff*z['spot']*np.abs(h)
    error = _gap(z['collateral']-coeff)
    require(np.isfinite(room).all() and np.isfinite(slack).all()
            and (coeff > 0.).all() and (q > 0.).all(), 'Original financial futures and collateral')
    return room, slack, error


def _edges(t, x, z):
    m, p, n = t.m, t.m.p, len(x)
    y = m.successors(x, z)
    require(y.shape == (n, 16, 27), 'Sixteen native branches')
    twin = y[:, 1::2]-y[:, ::2]
    collateral = p.shock_persistence[3]*x[:, 3, None]+p.shock_scales[3]*m.eps[:, 3]
    err = _gap(twin[:, :, :3], twin[:, :, 4:], y[:, :, 3]-collateral,
               y[:, :, 11:14]-z['next_bonds'][:, None, :3],
               y[:, :, 14:16]-z['h'][:, None, :2], y[:, :, 16]-z['forward'][:, None])
    return y, err


def _fold(a):
    return a.reshape(len(a), 8, 2).sum(2)


def _audit_sign(t, x, v, j):
    m, p, n = t.m, t.m.p, 8**j
    x1, x2, x3 = x[j:j+3]
    v1, v2, v3 = v[j:j+3]
    z1, z2 = t.allocation(x1, v1), t.allocation(x2, v2)
    z3 = t.allocation(x3, v3)
    P1, F1, c1 = _price_fields(z1)
    P2, F2, c2 = _price_fields(z2)
    P3, c3 = z3['spot'], z3['consumption'][:, 3]
    require(np.isfinite(P3).all() and (P3 > 0.).all(), 'Positive next settlement spot')
    del z3

    y2, edge1 = _edges(t, x1, z1)
    full_x2 = y2.reshape(-1, 27)
    full_z2 = t.allocation(full_x2, np.repeat(v2, 2, axis=0))
    full_P2, full_F2, full_c2 = _price_fields(full_z2)
    y3, edge2 = _edges(t, full_x2, full_z2)
    native_v3 = v3.reshape(n, 8, 8, 32).repeat(2, axis=1).repeat(2, axis=2)
    full_z3 = t.allocation(y3.reshape(-1, 27), native_v3.reshape(-1, 32))
    full_P3, full_c3 = full_z3['spot'], full_z3['consumption'][:, 3]
    require(np.isfinite(full_P3).all() and (full_P3 > 0.).all(), 'Positive native settlement spot')
    del full_z3

    w1 = _weights(p, c1, c2, t.prob)
    w1_native = _weights(p, c1, full_c2, m.prob)
    w2 = _weights(p, c2, c3, t.prob)
    w2_native = _weights(p, full_c2, full_c3, m.prob)
    H1 = (w1*F2.reshape(n, 8)).sum(1)
    H1_native = (w1_native*full_F2.reshape(n, 16)).sum(1)
    expected_F2 = (w2*P3.reshape(n*8, 8)).sum(1)
    native_expected_F2 = (w2_native*full_P3.reshape(n*16, 16)).sum(1)
    room1, slack1, coeff1 = _finance(t, x1, z1)
    room2, slack2, coeff2 = _finance(t, full_x2, full_z2)

    cells = y3.reshape(n, 8, 2, 8, 2, 27)
    native = lambda a: a.reshape(n, 8, 2, 8, 2)
    compact = lambda a: a.reshape(n, 8, 8)
    check = dict(
        state=_gap(edge1, edge2, y2[:, 1::2].reshape(-1, 27)-x2,
                   cells[:, :, 1, :, 1].reshape(-1, 27)-x3),
        prices=_gap(full_P2-np.repeat(P2, 2), full_F2-np.repeat(F2, 2),
                    native(full_P3)-compact(P3)[:, :, None, :, None]),
        weights=_gap(w1-_fold(w1_native), np.repeat(w2, 2, axis=0)-_fold(w2_native)),
        mark=_gap(H1-H1_native),
        nested=_gap(np.repeat(expected_F2, 2)-native_expected_F2),
        collateral=_gap(coeff1, coeff2),
        next_quote=_gap(F2-expected_F2, full_F2-native_expected_F2))
    require(max(u for k,u in check.items() if k != 'next_quote') <= IDENTITY,
            'Native and retained histories, prices, conditional weights and collateral agree')

    eligible1 = (room1 > TOL) & (slack1 > 0.)
    eligible2 = (room2 > TOL) & (slack2 > 0.)
    quote_ok = (np.abs(full_F2-native_expected_F2) <= TOL).reshape(n, 8, 2).all(2)
    quote_ok &= (np.abs(F2-expected_F2) <= TOL).reshape(n, 8)
    supported = eligible2.reshape(n, 8, 2).all(2) & quote_ok
    return dict(weights=w1, H1=H1, F2=F2.reshape(n, 8), P1=P1, F1=F1,
                expected_F2=expected_F2.reshape(n, 8), supported=supported,
                opening_eligible=eligible1,
                checks=dict(error=check, opening_room=float(room1.min()), opening_slack=float(slack1.min()),
                            next_room=float(room2.min()), next_slack=float(slack2.min()),
                            next_count=n*8, next_native_count=n*16,
                            next_eligible_count=int(eligible2.sum()),
                            supported_count=int(supported.sum())))


def _audit_layers(t, x, v, starts, sign, layers):
    require(len(x) == len(v) == 5 and all(type(j) is int and j in (1, 2) for j in layers)
            and (t.ix, t.mode, t.closure, t.extra, t.lam) == (1, 'near', 'worker', False, 1.)
            and t.m.pickup_r == .09375 and t.m.title_excluded == 0. and t.volume > TOL
            and np.array_equal(t.prob, np.full(8, .125))
            and np.array_equal(t.m.prob, np.full(16, .0625)), 'Original D and unchanged horizon')
    for n,a,b in zip(ref.COUNTS, x, v, strict=True):
        require(a.shape == (n, 27) and b.shape == (n, 32) and np.isrealobj(a) and np.isrealobj(b)
                and np.isfinite(a).all() and np.isfinite(b).all(), 'Original real state and controls')
    runs = {j: [] for j in layers}
    p, saved = t.m.p, t.s
    try:
        for side, root in enumerate(starts):
            t.s = root.copy()
            rebuilt = ref.control.arrival.b.states(t, v)
            for d,(a,b) in enumerate(zip(x, rebuilt, strict=True)):
                diff = a-b
                diff[:, 3] -= side*2.*p.shock_scales[3]*p.shock_persistence[3]**d
                require(_gap(diff) <= IDENTITY, 'Rebuilt original collateral root and inherited states')
            for j in layers:
                runs[j].append(_audit_sign(t, rebuilt, v, j))
    finally:
        t.s = saved
    out = {}
    for j, (upper, lower) in runs.items():
        fields = ('weights', 'H1', 'F2', 'P1', 'F1', 'expected_F2')
        fold = _gap(*(upper[k]-lower[k] for k in fields))
        require(fold <= IDENTITY, 'Same price and conditional weights across opening collateral signs')
        supported = upper['supported'] & lower['supported']
        out[j] = dict(j=j, passed=bool(supported.all()), supported=supported,
                      opening_eligible=upper['opening_eligible'] & lower['opening_eligible'],
                      checks=dict(root_fold=fold, signs={sign:upper['checks'], sign-1:lower['checks']}),
                      **{k:upper[k] for k in fields})
    return out


def audit(t, x, v, key, j):
    """Check one installed original D case with positive-root states and original #571 key.

    The rolled near quote F2 remains the original quote. H1 is its conditional
    financing-kernel mark. Its calculation does not open a new position.
    """
    starts = ref.original.freeze(t, x[0], key)['starts']
    return _audit_layers(t, x, v, starts, key['sign'], (j,))[j]


def _receipts(lab, edition):
    """Check the signed #816 roster by metadata; authenticate selected residuals on demand."""
    public = read(ref.PUBLIC)
    ref.verify(public)
    code = public['code']
    home = ref.private(lab)/edition
    records = {}
    for k in range(8):
        lane = read(home/f'lane{k}.json')
        require(lane['code'] == code and [(day,i) for day,i,_ in lane['items']]
                == [(day,k) for day in ref.DAYS], 'Original #816 signed calendar')
        for day,i,seal in lane['items']:
            r = read(ref.path(home, day, i)/'audit.json')
            ref.validate((day,i), r)
            require(r['inputs']['code'] == code and ref.canonical(r) == seal, 'Unchanged signed #816 item')
            records[day,i] = r
    require(ref.canonical([records[k] for k in ref.PAIRS]) == public['reference'],
            'Matches complete public #816 reference')
    return home, public, records


def stream(lab, edition, lane=0, parts=1, days=None, *, all_levels=False):
    """Yield (day, pair, anchor) in original order. Default dates are the #796 starts.

    By default anchor uses each original target layer; all_levels adds anchor
    results keyed by layer in `levels`, including the unchanged original target.
    """
    days = DAYS if days is None else tuple(days)
    require(edition in ('A', 'B') and type(parts) is int and parts in (1, 2, 4, 8)
            and type(lane) is int and lane in range(parts) and bool(days)
            and tuple(d for d in ref.DAYS if d in days) == days and len(DAYS) == 20,
            'Registered archive edition, partition and calendar')
    home, public, records = _receipts(lab, edition)
    study = lab.parent.parent
    base, root = (study/name for name in ('交付与存量_20261226', '交付与货权_20261227'))
    remaining = {(day,k) for day in days for k in range(lane, 8, parts)}
    for day,k,j,t,(x,v),seal,_,key in ref.signed.stream(base, root, edition, lane, parts):
        if day not in days:
            continue
        require((day,k) in remaining and j == (2 if day == '2026-03' else 1),
                'No duplicate cases and unchanged delayed target')
        record = ref.check_file(ref.path(home, day, k), public['code'], day, k, ref.canonical(seal))
        require(record == records[day,k], 'Same #816 record and signed controls')
        saved = t.s
        try:
            t.s = x[0][0].copy()
            with ref.control.model.installed(t, 'both'), np.errstate(all='raise', under='ignore'):
                starts = ref.original.freeze(t, x[0], key)['starts']
                checks = _audit_layers(t, x, v, starts, key['sign'], (1, 2) if all_levels else (j,))
        finally:
            t.s = saved
        result = dict(checks[j], reference=public['reference'], seal=record['inputs']['seal'])
        if all_levels:
            result['levels'] = checks
        remaining.remove((day,k))
        yield day,k,result
        if not remaining:
            break
    require(not remaining, 'Every requested calendar address was delivered')

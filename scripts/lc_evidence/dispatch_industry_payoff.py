"""Read terminal payoff branches on the signed #877 addresses for #878."""
from pathlib import Path

import numpy as np

from . import dispatch_industry_roll_support as roll
from .record import ROOT, digest, read, require


anchor, ref = roll.old.anchor, roll.old.anchor.ref
DAYS = anchor.DAYS
FILES = list(dict.fromkeys([*roll.FILES, roll.PUBLIC, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_payoff.py']))
PRICE_FIELDS = ('P3', 'w2', 'F2', 'weights', 'H1', 'P1', 'F1')


def _spot_cons(z):
    price, consumption = z['spot'], z['consumption'][:, 3]
    require(np.isfinite(price).all() and (price > 0.).all(), 'Positive real settlement prices')
    return price, consumption


def _payoffs(t, x, v, j):
    """One original root sign, evaluating the second edge on 8 and 16 branches."""
    n, p = 8**j, t.m.p
    x1, x2, x3 = x[j:j+3]
    v1, v2, v3 = v[j:j+3]
    z1 = t.allocation(x1, v1)
    z2 = t.allocation(x2, v2)
    P1, F1, c1 = anchor._price_fields(z1)
    _, F2, c2 = anchor._price_fields(z2)
    P3, c3 = _spot_cons(t.allocation(x3, v3))
    w1 = anchor._weights(p, c1, c2, t.prob)
    w2 = anchor._weights(p, c2, c3, t.prob)

    y2, e1 = anchor._edges(t, x1, z1)
    full_x2 = y2.reshape(-1, 27)
    full_z2 = t.allocation(full_x2, np.repeat(v2, 2, axis=0))
    _, native_F2, full_c2 = anchor._price_fields(full_z2)
    y3, e2 = anchor._edges(t, full_x2, full_z2)
    controls = v3.reshape(n, 8, 8, 32).repeat(2, axis=1).repeat(2, axis=2)
    native_P3, full_c3 = _spot_cons(t.allocation(y3.reshape(-1, 27), controls.reshape(-1, 32)))
    native_w1 = anchor._weights(p, c1, full_c2, t.m.prob)
    native_w2 = anchor._weights(p, full_c2, full_c3, t.m.prob)

    cells = y3.reshape(n, 8, 2, 8, 2, 27)
    error = anchor._gap(e1, e2, y2[:, 1::2].reshape(-1, 27)-x2,
                        cells[:, :, 1, :, 1].reshape(-1, 27)-x3,
                        native_F2-np.repeat(F2, 2),
                        native_P3.reshape(n, 8, 2, 8, 2)-P3.reshape(n, 8, 1, 8, 1),
                        anchor._fold(native_w1)-w1,
                        anchor._fold(native_w2)-np.repeat(w2, 2, axis=0),
                        w1.sum(1)-1., w2.sum(1)-1.)
    room1, slack1, coeff1 = anchor._finance(t, x1, z1)
    room2, slack2, coeff2 = anchor._finance(t, full_x2, full_z2)
    gap8 = F2-(w2*P3.reshape(n*8, 8)).sum(1)
    gap16 = native_F2-(native_w2*native_P3.reshape(n*16, 16)).sum(1)
    gap = anchor._gap(gap8, gap16)
    require(max(error, coeff1, coeff2) <= anchor.IDENTITY and gap <= anchor.TOL
            and min(room1.min(), room2.min()) > anchor.TOL
            and min(slack1.min(), slack2.min()) > 0., 'Original #877 valuation and eligibility')
    F2 = F2.reshape(n, 8)
    return dict(j=j, P3=P3.reshape(n, 8, 8), w2=w2.reshape(n, 8, 8), F2=F2, weights=w1,
                H1=(w1*F2).sum(1), P1=P1, F1=F1, fold_error=error, quote_error=gap)


def _same_ledger(q, previous, j, pair):
    n = 8**j
    require(q['j'] == previous['j'] == j and previous['passed'] is True
            and np.asarray(previous['opening_eligible']).shape == (n,)
            and np.asarray(previous['supported']).shape == (n, 8)
            and np.all(previous['opening_eligible']) and np.all(previous['supported']),
            'Same #877 layer and all original eligibility conditions')
    signs = previous['checks']['signs']
    require(set(signs) == {str(2*pair), str(2*pair+1)}
            and all(z['next_count'] == n*8 and z['next_native_count'] == n*16
                    for z in signs.values()), 'Same #877 paired roots and branch counts')
    expected_F2 = (q['P3']*q['w2']).sum(2)
    for name, actual in [(k,q[k]) for k in ('F2','weights','H1','P1','F1')]+[('expected_F2',expected_F2)]:
        old = np.asarray(previous[name])
        require(old.shape == actual.shape and anchor._gap(old-actual) <= anchor.IDENTITY,
                'Same #877 address and '+name)


def _audit(t, x, v, key, j, pair, ledger):
    """Require the two independently rebuilt roots to give the same arrays."""
    require(j in (1, 2) and key['sign'] == 2*pair+1, 'Original date and collateral root')
    starts = ref.original.freeze(t, x[0], key)['starts']
    checks = []
    old = t.s
    p = t.m.p
    try:
        for side,root in enumerate(starts):
            t.s = root.copy()
            xs = ref.control.arrival.b.states(t, v)
            for d,(original, rebuilt) in enumerate(zip(x, xs, strict=True)):
                err = original-rebuilt
                err[:, 3] -= side*2.*p.shock_scales[3]*p.shock_persistence[3]**d
                require(anchor._gap(err) <= anchor.IDENTITY, 'Unchanged #816 state and collateral root')
            q = _payoffs(t, xs, v, j)
            _same_ledger(q, ledger, j, pair)
            checks.append(q)
    finally:
        t.s = old
    a, b = checks
    diff = anchor._gap(*(a[k]-b[k] for k in PRICE_FIELDS))
    require(diff <= anchor.IDENTITY, 'Both collateral roots give the same payoffs and weights')
    return dict(j=j, **{k:a[k] for k in PRICE_FIELDS},
                checks=dict(root_error=diff, fold_error=max(q['fold_error'] for q in checks),
                            quote_error=max(q['quote_error'] for q in checks)))


def _lane_book(lab, edition, lane):
    body = read(roll.PUBLIC)
    roll.verify(body)
    home = roll.old.home(lab)
    path = home/f'{edition}{lane}.json'
    other = home/f'{"B" if edition == "A" else "A"}{lane}.json'
    sealed = body['ledgers']['lanes'][lane]
    require(digest(path) == digest(other) == sealed, 'Both #877 archives match the public lane seal')
    row = read(path)
    require(row['signature'] == roll.old.signature() and row['lane'] == lane
            and tuple(row['ledgers']) == DAYS, 'Same #877 code, lane and full calendar')
    return row['ledgers'], sealed, digest(roll.PUBLIC)


def build(lab, edition, lane):
    """Return a {day: arrays, checks and proof} dict for one original #877 lane.

    In P3 and w2 the axes are first-month node, second-month successor and
    settlement-month successor conditional on that second-month node.
    """
    require(edition in ('A', 'B') and type(lane) is int and lane in range(8), 'Original edition and lane')
    old, old_sha, old_public = _lane_book(lab, edition, lane)
    home, public, records = anchor._receipts(lab, edition)
    study = lab.parent.parent
    base, root = (study/name for name in ('交付与存量_20261226', '交付与货权_20261227'))
    out = {}
    for day,k,j,t,(x,v),seal,_,key in ref.signed.stream(base, root, edition, lane, 8):
        if day not in old:
            continue
        require(k == lane and day not in out and j == (2 if day == '2026-03' else 1),
                'Exact #877 lane and delayed opening')
        opening = ref.canonical(seal)
        record = ref.check_file(ref.path(home,day,k), public['code'], day, k, opening)
        require(record == records[day,k] and old[day]['seal'] == opening
                and old[day]['reference'] == public['reference'], 'Same #877 and #816 signed tree')
        saved = t.s
        try:
            t.s = x[0][0].copy()
            with ref.control.model.installed(t, 'both'), np.errstate(all='raise', under='ignore'):
                q = _audit(t, x, v, key, j, lane, old[day])
        finally:
            t.s = saved
        q['proof'] = dict(lane=lane, opening=opening, tree=seal['tree'], rows=record['rows'],
                          reference=public['reference'], ledger=old_sha, public_ledger=old_public,
                          reference_path=ref.PUBLIC.relative_to(ROOT).as_posix(),
                          ledger_path=roll.PUBLIC.relative_to(ROOT).as_posix())
        out[day] = q
    require(tuple(out) == DAYS, 'Complete original twenty-month lane')
    return out

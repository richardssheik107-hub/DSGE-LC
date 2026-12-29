"""#828. Third monthly quote on the first two levels of a signed D tree.

Keep the original history. A new position is marked once, at next month's
second quote, before that node trades. Only marginal directions are tested.
"""
from pathlib import Path

import numpy as np

from . import dispatch_v2_book_rows as rows
from .record import ROOT, require

REG = ROOT/'references/lc_evidence_dispatch_industry_third_20261229.json'
FILES = list(dict.fromkeys([*rows.FILES, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_third.py']))
TOL, EPS, OWNERS = rows.TOL, rows.EPS, rows.OWNERS
ERRORS = ('book', 'probability', 'fold', 'kernel', 'cash', 'budget', 'vertex',
          'tilt', 'bracket', 'decomp', 'constant')
peak = rows.peak


def _vertices(d1, d2, d3, h, limit):
    """Support vs all six signed vertices, net of the actual near position."""
    gaps = np.stack((d1, d2, d3), axis=2)
    gain = np.max(abs(gaps), axis=2)-h*d1/limit
    vertices = limit*np.vstack((np.eye(3), -np.eye(3)))
    directions = np.broadcast_to(vertices, (*h.shape, 6, 3)).copy()
    directions[:, :, :, 0] -= h[:, :, None]
    best = np.sum(directions*gaps[:, :, None, :], axis=3).max(2)
    return gain, best, peak(best-limit*gain, best/limit-gain)


def _weights(p, now, future, prob):
    """Each owner has its own consumption SDF. Include physical mass once."""
    n, k = len(now), len(prob)
    c = now[:, None, 1:]
    y = future.reshape(n, k, 4)[:, :, 1:]
    require(min(c.min(), y.min(), p.beta) > 0., 'Positive CRRA pricing inputs')
    w = p.beta*(c/y)**np.asarray(p.gamma[1:])*prob[None, :, None]
    require(np.isfinite(w).all() and w.min() > 0., 'Strictly positive branch prices')
    return w


def _revaluation(F1, H1, H, J, weight):
    """Physical mean, Jensen terms and finance-weighted exponential identity."""
    require(min(F1.min(), H1.min(), H.min(), J.min()) > 0., 'Positive log arguments')
    a = np.log(J/H)
    u = np.log(H1/F1)-a[:, None]
    mf, mh = F1.mean(1), H1.mean(1)
    risk = np.log(mh/J)-np.log(mf/H)
    jensen = (np.log(H1).mean(1)-np.log(mh))-(np.log(F1).mean(1)-np.log(mf))
    w = weight*F1
    tilt = abs((w*np.exp(u)).sum(1)/w.sum(1)-1.)
    lo, hi = u.min(1), u.max(1)
    bracket = np.maximum(np.maximum(lo, -hi), 0.)
    constant = np.where(hi-lo <= EPS, peak(u), 0.)
    decomp = abs(u.mean(1)-risk-jensen)
    return dict(u=u, a=a, risk=risk, jensen=jensen), dict(
        tilt=tilt, bracket=bracket, decomp=decomp, constant=constant)


def _old(t, X, V, book):
    """Reconcile every #819 column, including immediate child dates and failures."""
    actual, _ = rows.extract(t, X, V, 2)
    archive = rows.rows.real(book, (73, len(rows.BOOK)))
    rebuilt = np.column_stack([actual[k] for k in rows.BOOK])
    err = peak(archive-rebuilt)

    def both(values):
        return np.column_stack((values[:9], values[1:].reshape(9, 8)))

    old = dict(zip(rows.BOOK, archive.T, strict=True))
    outside = np.zeros(73, dtype=bool)
    eligible = np.ones(73, dtype=bool)
    slack = np.full(73, np.inf)
    for panel in (old, actual):
        valid = (panel['eligible_F'] == 1.) & (abs(panel['h_F']) < panel['limit']-TOL)
        slack = np.minimum(slack, np.minimum(panel['collateral_slack'], panel['child_slack']))
        eligible &= valid
        outside |= (panel['owner_out'] != 0.) | ~valid
        for k in rows.ERRORS:
            outside |= abs(panel[k]) > TOL
        for owner in OWNERS:
            outside |= ((panel['support_out_'+owner] != 0.) |
                        (abs(panel['kkt_'+owner]) > TOL) | (abs(panel['vertex_'+owner]) > TOL))
    outside |= (slack <= 0.)
    return (actual, both(err).max(1), both(outside).any(1), both(eligible).all(1),
            both(slack).min(1))


def _future_H(t, states, future, V):
    """Reprice each H' separately, even for the two collateral twins.

    The next controls correspond to the eight retained children of each
    retained parent. Repeat the parent *block*, then each child control.
    Dates 2 and 3 supply F'' only; no J is introduced there.
    """
    n = len(states)
    next_x = t.m.successors(states, future).reshape(n*16, 27)
    blocks = np.concatenate(V[2:4]).reshape(72, 8, 32)
    next_v = np.repeat(np.repeat(blocks, 2, axis=0), 2, axis=1).reshape(n*16, 32)
    nxt = t.allocation(next_x, next_v)
    w = _weights(t.m.p, future['consumption'], nxt['consumption'], t.m.prob)[:, :, 2]
    return (w*nxt['forward'].reshape(n, 16)).sum(1)/w.sum(1)

def evaluate(t, X, V, book):
    """Return nine parents in physical order, eight u's per parent.

    errors columns follow ERRORS. Budget residuals use TOL and identities EPS.
    out tests both support gains. Keep original failures separate from new ones.
    Malformed inputs that cannot replay #819 are not priceable and raise.
    """
    original, book_err, old_out, eligible, slack = _old(t, X, V, book)
    m, L = t.m, t.volume
    x, v = np.concatenate(X[:2]), np.concatenate(V[:2])
    z = t.allocation(x, v)
    y = m.successors(x, z).reshape(144, 27)
    child_v = np.repeat(np.concatenate(V[1:3]), 2, axis=0)
    child = t.allocation(y, child_v)
    weight = _weights(m.p, z['consumption'], child['consumption'], m.prob)
    mass = weight.sum(1)
    P1, F1 = (child[k].reshape(9, 16) for k in ('spot', 'forward'))
    H1 = _future_H(t, y, child, V).reshape(9, 16)

    def values(payoff):
        return (weight*payoff[:, :, None]).sum(1)/mass

    def saved(key):
        return np.column_stack([original[key+'_'+a][:9] for a in OWNERS])

    near, far, third = map(values, (P1, F1, H1))
    F, H, J = z['forward'], original['H'][:9], third[:, 2]
    d1, d2, d3 = near-F[:, None], far-H[:, None], third-J[:, None]
    h = z['h']
    gains, vertex, vertex_err = _vertices(d1, d2, d3, h, L)
    errors = dict(book=book_err, vertex=vertex_err)
    errors['probability'] = np.full(9, max(abs(m.prob-1./16).max(), abs(t.prob-.125).max(),
                                           abs(m.prob.reshape(8, 2).sum(1)-t.prob).max()))
    # Revalue the eight archived representatives independently, cancelling
    # parent marginal utility only within this parent and owner.
    y8 = np.concatenate(X[1:3])
    compact = t.allocation(y8, np.concatenate(V[1:3]))
    w8 = compact['consumption'].reshape(9, 8, 4)[:, :, 1:]**(-np.asarray(m.p.gamma[1:]))
    w8 *= t.prob[None, :, None]
    P8, F8, H8 = (original[k][1:].reshape(9, 8) for k in ('P', 'F', 'H'))
    checks = []
    for a, b, value in ((P1,P8,near), (F1,F8,far), (H1,H8,third)):
        checks += [a-np.repeat(b, 2, axis=1), (w8*b[:, :, None]).sum(1)/w8.sum(1)-value]
    folded_mass = m.p.beta*z['consumption'][:, 1:]**np.asarray(m.p.gamma[1:])*w8.sum(1)
    errors['fold'] = peak(*checks, folded_mass-mass,
                          y.reshape(9, 16, 27)[:, 1::2]-y8.reshape(9, 8, 27))
    mark = (weight*(H1-J[:, None])[:, :, None]).sum(1)/mass
    errors['kernel'] = peak(mass-saved('mass'), near-saved('near'), far-saved('far'),
                            d1-saved('d1'), d2-saved('d2'), d2[:, 2], mark-d3, mark[:, 2])

    # The two added positions are zero, not offsetting trades. Check every
    # owner's cash account before new purchases and all three position limits.
    h2, h3 = saved('h_far'), np.zeros_like(h)
    transfer = ((F1-H[:, None])[:, :, None]*h2[:, None, :] +
                (H1-J[:, None])[:, :, None]*h3[:, None, :])
    inherited = (P1-F[:, None])[:, :, None]*h[:, None, :]
    cash = rows._cash(t, y, child_v, child, transfer.reshape(-1, 3))
    errors['cash'] = peak(transfer, transfer.sum(2), h2, h3, h2.sum(1), h3.sum(1),
                          h-saved('h'), h.sum(1), np.maximum(abs(h)+abs(h2)+abs(h3)-L, 0.),
                          cash['transfer'].reshape(9, 16, 3)-inherited,
                          cash['payment_error'].reshape(9, 16))
    errors['budget'] = peak(cash['budget_error'].reshape(9, 16), original['budget_error'][:9])
    expanded, identities = _revaluation(F1, H1, H, J, weight[:, :, 2])
    compact_u = np.log(H8/F8)-expanded['a'][:, None]
    errors['fold'] = peak(errors['fold'], expanded['u']-np.repeat(compact_u, 2, axis=1))
    expanded['u'] = compact_u
    identities['decomp'] = peak(identities['decomp'],
                               compact_u.mean(1)-expanded['risk']-expanded['jensen'])
    errors.update(identities)
    err = np.column_stack([errors[k] for k in ERRORS])
    threshold = np.array([TOL if k == 'budget' else EPS for k in ERRORS])
    invalid = (err > threshold).any(1)
    out = (abs(gains) > TOL) | (abs(vertex) > TOL)
    result = dict(**expanded, J=J, gains=gains, vertex=vertex, margin=abs(d1)-abs(d3), d3=d3,
                  errors=err, eligible=eligible & (slack > 0.), old_out=old_out, slack=slack,
                  invalid=invalid, out=out)
    require(all(len(a) == 9 and np.isfinite(a).all() for a in result.values()),
            'Nine complete finite parents or explicit failure')
    return result

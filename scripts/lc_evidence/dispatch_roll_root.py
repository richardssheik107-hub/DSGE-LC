"""#618. Check only the frozen root and its immediate successor decisions.

No terminal closure or optimizer is invoked. Successor subtrees must have
their own receipts. Residual vectors and node-level diagnostics stay local.
"""
from pathlib import Path

import numpy as np

from . import dispatch_screen as screen
from .record import require


FILES = list(dict.fromkeys([*screen.FILES, Path(__file__).resolve()]))
STATE = screen.arrival.b.K['state']
ALIASES = {'transition_plan': 'transition', 'shock_all': 'shock', 'paid_carry': 'transition'}


def _rows(t, x, v, future, choices, errors):
    # Separate from parent(), which compares 16-way investor and producer
    # conditions to the folded system. Here use the actual 32-row solver API.
    current = t.allocation(x, v)
    expanded = t.allocation(future, np.repeat(choices, 2, axis=0))
    folded = {k: value[1::2] for k, value in expanded.items()}
    result = {}
    for scaled, label in ((False, 'raw'), (True, 'scaled')):
        eq = t.equations(x, current, folded, scaled)
        require(eq.shape == (1, 32) and eq.dtype.kind == 'f' and np.isfinite(eq).all(),
                'One finite real root vector of 32 equations')
        peak = screen.peak(eq)
        # parent() takes max(|independent 26|, |submitted 32|). The two
        # peaks can therefore differ by at most the audited fold discrepancy.
        difference = errors[label] - peak
        rounding = 32*np.finfo(float).eps*max(1., peak, errors[label])
        require(-rounding <= difference <= errors['fold_'+label]+rounding,
                'Root vector peak inconsistent with expanded audit')
        result[label+'_rows'] = eq[0].astype(float).tolist()
    return result


def _check(t, X, V, key, sign):
    m = t.m
    # Reconstruct independently of the stored opening and of the sign twin.
    base = screen.old.root(t, key['cover'], sign, key['ratio'], key['delta'])
    t.s = screen.model.opening(m, base)
    x = t.s[None]
    expected = screen.signed._opening(t, key['cover'], sign)
    expected[[0, 23]] += key['delta'][0]
    expected[1] += key['delta'][1]
    expected[17] = key['ratio']*m.c0.q
    prepaid = (m.e/m.loss + m.pickup_r)*m.c0.commitment
    expected[18] = key['cover']*m.c0.q - prepaid
    maxima = dict(initial=screen.peak(t.s-expected, t.s[18]+prepaid-key['cover']*m.c0.q))
    minima = {}
    z, err, low, *_ = screen.accounts.controls(t, x, V[0])
    screen.combine(maxima, err)
    screen.combine(minima, low, True)
    y = screen.timed.transition(t, x, z)
    require(y.shape == (1, 16, 27) and np.isfinite(y).all(), 'Complete root kernel')
    kept = y[0, 1::2]
    # The archive stores only the positive root and the positive member of
    # each sibling pair. Only collateral's inherited state changes in the twin.
    for j, rebuilt in enumerate((x, kept)):
        correction = np.zeros_like(rebuilt)
        if sign != key['sign']:
            correction[:, 3] = 2.*m.p.shock_scales[3]*m.p.shock_persistence[3]**j
        screen.arrival.rr.close(X[j]-rebuilt, correction, STATE)

    errors, room = screen.parent(t, x, z, kept, V[1], False)
    errors.update(transition_plan=screen.peak(kept[:, 17]-z['planned'][0]),
                  shock_all=screen.signed._innovation_error(m, x, kept))
    screen.combine(maxima, errors)
    screen.combine(minima, room, True)
    rows = _rows(t, x, V[0], y[0], V[1], errors)
    # Retain #606's net-fee and downstream debt gates for both evaluated levels.
    margins = screen.arrival.s.d.margins(t, [x, kept], V[:2])
    require([(r['month'], r['n']) for r in margins] == [(0, 1), (1, 8)], 'Root margin coverage')
    screen.combine(minima, {'net_fee': min(r['net'] for r in margins)}, True)
    failed = {k: a for k, a in maxima.items() if a > screen.ck.threshold(ALIASES.get(k, k))}
    bad = {k: a for k, a in minima.items() if a <= 0.}
    if any(r['over'] for r in margins):
        failed['debt_over'] = max(-r['min_debt'] for r in margins)
    passed = not failed and not bad and not any(r['nonpositive'] for r in margins)
    return dict(sign=sign, passed=passed, maxima=maxima, minima=minima,
                failed=failed, bad=bad, **rows)


def roots(t, X, V, key):
    """Return positive, then negative, collateral-root checks on d4/d5 trees."""
    screen.old.informed._index(key['sign'], range(1, 16, 2))
    require(len(X) == len(V) and len(V) in (5, 6), 'Original d4 or extended d5')
    for j in range(2):
        for a, width in ((X[j], 27), (V[j], 32)):
            require(isinstance(a, np.ndarray) and a.shape == (8**j, width)
                    and a.dtype.kind == 'f' and np.isfinite(a).all(), 'Real root and first children')
    m = t.m
    require(m.title_excluded == 0. and 'guard_rho' not in vars(m) and
            (m.pickup_r, m.flex_k) in ((0., 0.), (.5*m.e*(1.-m.late), m.u)),
            'Identity or full both arm only')
    original = t.s
    require(original.shape == (27,) and np.isfinite(original).all(), 'Finite positive root')
    screen.arrival.rr.close(original, X[0][0], STATE)
    k = int(key['sign'])
    try:
        return [_check(t, X, V, key, sign) for sign in (k, k-1)]
    finally:
        t.s = original

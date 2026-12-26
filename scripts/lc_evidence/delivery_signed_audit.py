"""#515. Audit five transitions of each full-amplitude #489 collateral pair."""

from itertools import product
from pathlib import Path

import numpy as np

from model.dsge.parameters import Parameters
from . import delivery_arrival as a
from .record import read, require

H = 5
ck = a.ck
FILES = list(dict.fromkeys([*a.FILES, Path(__file__).resolve()]))
# Compressed row 4*d + 2*m + j has both collateral twins; bit 1 means positive.
SIGNS = np.array(list(product((-1., 1.), repeat=3)))


def _layout(x, v):
    require(len(x) == len(v) == H + 1, 'Five transitions and a terminal layer')
    for j, (states, controls) in enumerate(zip(x, v, strict=True)):
        for rows, width in ((states, 27), (controls, 32)):
            require(rows.shape == (8**j, width) and rows.dtype.kind in 'fiu'
                    and np.isfinite(rows).all(), 'Complete finite state and control layers')


def _opening(t, cover, k):
    """Reconstruct the reference state from #441 loadings and #480 custody."""
    m = t.m
    require(t.ix in (1, 3) and t.id == 6 and t.mode in ('near', 'free')
            and t.closure == 'worker' and not t.extra and t.consumption == 9
            and t.ns == m.ns == 27 and t.nu == 32 and m.nu == 26 and m.npositive == 24
            and tuple(m.p.debt_floors) == (-.5, -.5, -.5) and m.loss == m.p.inventory_survival,
            'Original arrival model and boundary')
    state = ck.timed.center(t).copy()
    require(not state[:4].any() and not state[23:25].any(), 'No prior demand news')
    timed = ck.timed.timed.alt
    i, scheme, family = timed.CASES[t.ix]
    _, _, price, signal = timed.sc.CASES[i]
    demand = timed.loading(signal, scheme, family)
    cost = timed.sc.cost
    material = cost.validate(read(cost.OUT))['settings'][price]['sigma']
    base = Parameters()
    scales = np.asarray(m.primitive) * [m.now, 1., 1., 1.]
    require(tuple(m.p.shock_names) == ('z_omega', 'z_m', 'z_pj', 'z_kappa')
            and tuple(m.p.shock_persistence) == tuple(base.shock_persistence)
            and abs(m.primitive[0] - demand) <= 1.e-12
            and tuple(m.primitive[1:]) == (material, *base.shock_scales[2:])
            and np.all(scales > 0.) and np.array_equal(scales, m.p.shock_scales),
            'Original timing, shock order and scales')
    require(np.array_equal(m.eps[:, :3], np.repeat(SIGNS, 2, axis=0))
            and np.array_equal(m.eps[:, 3], np.tile([-1., 1.], 8)), 'Collateral pair order')
    state[:3] = SIGNS[k // 2] * scales[:3]
    state[3] = (1. if k % 2 else -1.) * scales[3]
    state[[5, 19]] = m.c0.commitment
    state[18] = cover * m.c0.q - m.e * m.c0.commitment / m.loss
    return state


def _innovation_error(m, state, children):
    """Use innovations, not the signs of persistent state levels, for #510."""
    child = children.reshape(len(state), 8, 27)
    observed = child[:, :, :3].copy()
    observed[:, :, 0] -= child[:, :, 23]
    observed[:, :, 1:] -= state[:, None, 1:3] * np.asarray(m.p.shock_persistence[1:3])
    return ck.peak(observed - SIGNS * np.asarray(m.p.shock_scales[:3]))


def audit(t, x, v, cover, k):
    """Check one signed root, expanding each stored parent to sixteen successors."""
    _layout(x, v)
    require(isinstance(k, (int, np.integer)) and not isinstance(k, bool) and 0 <= k < 16,
            'Signed root index')
    expected = _opening(t, cover, k)
    m = t.m
    opening = x[0][0]
    initial = ck.peak(t.s - opening, t.s - expected, opening - expected,
                      opening[18] + m.e * opening[19] / m.loss - cover * m.c0.q)
    maximum, minimum = dict(initial=initial), {}
    branches = 0
    for j, (states, controls) in enumerate(zip(x, v, strict=True)):
        width = 768 if j == H else 80
        for start in range(0, len(states), width):
            stop = min(start + width, len(states))
            state, policy = states[start:stop], controls[start:stop]
            decision, errors, room, *_ = ck.credit.controls(t, state, policy)
            ck.combine(maximum, errors)
            ck.combine(minimum, room, True)
            if j == H:
                ck.combine(maximum, ck.combined.leaf(t, state, policy, decision))
                continue
            block = slice(8 * start, 8 * stop)
            children = x[j + 1][block]
            ck.combine(maximum, dict(shock=_innovation_error(m, state, children)))
            errors, room = ck.parent(t, state, decision, children, v[j + 1][block], j + 1 == H)
            ck.combine(maximum, errors)
            ck.combine(minimum, room, True)
            branches += 16 * len(state)
    require(branches == 16 * (8**H - 1) // 7, 'Full dynamic branch count')
    return dict(failed={key: u for key, u in maximum.items() if not u <= ck.threshold(key)},
                bad={key: u for key, u in minimum.items() if not u > 0.},
                minimum=min(minimum.values()), raw=maximum['raw'], scaled=maximum['scaled'],
                initial=initial, branches=branches)


def test(t, x, v, cover, k):
    """Audit both collateral signs with unchanged controls and restore the caller's state."""
    require(isinstance(k, (int, np.integer)) and not isinstance(k, bool) and k in range(1, 16, 2),
            'Start with the positive collateral twin')
    _layout(x, v)
    original = t.s
    records = []
    try:
        for sign in (int(k), int(k) - 1):
            t.s = a.root(t, cover, sign, 1.)
            y = a.b.states(t, v)
            for j, (saved, rebuilt) in enumerate(zip(x, y, strict=True)):
                if sign == k:
                    a.rr.close(saved, rebuilt, a.b.K['state'])
                else:
                    delta = np.zeros_like(rebuilt)
                    delta[:, 3] = 2. * t.m.p.shock_scales[3] * t.m.p.shock_persistence[3]**j
                    a.rr.close(saved - rebuilt, delta, a.b.K['state'])
            scan = audit(t, y, v, cover, sign)
            limit = t.measure(y, v)['limit']
            margins = a.s.d.margins(t, y, v)
            require([(r['month'], r['n']) for r in margins] == [(j, 8**j) for j in range(H + 1)],
                    'Every level has a margin report')
            passed = a.s.d.accepted(scan, limit) and all(
                not (r['nonpositive'] or r['over']) for r in margins)
            records.append(dict(sign=sign, scan=scan, limit=limit, passed=bool(passed), margins=margins))
    finally:
        t.s = original
    return records

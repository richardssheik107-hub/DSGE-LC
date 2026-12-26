"""#558. Verify a #544 opening with inherited demand and material states."""

from pathlib import Path

import numpy as np

from . import delivery_informed_verify as informed
from .record import ROOT, require

H, ck = informed.H, informed.ck
arrival = informed.arrival
DOC = ROOT / 'references/lc_evidence_delivery_memory_verify_20261226.json'
FILES = [*informed.FILES, DOC, Path(__file__).resolve()]


def bounds(t):
    """Return the symmetric bounds for the pre-innovation demand and material states."""
    m = t.m
    rho, rho_m = m.p.shock_persistence[:2]
    demand, material = m.primitive[:2]
    require(m.end == 0. and m.now > 0. and m.later >= 0. and m.now + m.later == 1.
            and 0. <= rho < 1. and 0. <= rho_m < 1. and demand > 0. and material > 0.,
            'Bounded nonnegative persistence, positive loadings and no second demand lag')
    radius = np.array([(rho * m.now + m.later) * demand / (1. - rho),
                       rho_m * material / (1. - rho_m)], dtype=float)
    require(np.isfinite(radius).all(), 'Finite history bounds')
    return radius


def _history(t, delta):
    shift = np.asarray(delta)
    require(shift.shape == (2,) and shift.dtype.kind in 'fiu' and np.isfinite(shift).all(),
            'Two finite real history offsets')
    radius = bounds(t)
    require(np.all(shift >= -radius) and np.all(shift <= radius), 'History is outside its registered bounds')
    return shift.astype(float, copy=False)


def root(t, cover, k, ratio, delta):
    """Rebuild one #544 root, preserving the positive or negative collateral sign."""
    history = _history(t, delta)
    state = informed.root(t, cover, k, ratio)
    state[[0, 23]] += history[0]
    state[1] += history[1]
    return state


def _audit(t, x, v, cover, sign, ratio, history):
    # Every original audit gate after the initial-state identity is shared
    # with #545. Reconstruct the shifted initial identity independently.
    scan = informed._audit(t, x, v, cover, sign, ratio)
    m = t.m
    expected = ck.timed.center(t).copy()
    innovation = m.eps[sign] * np.asarray(m.p.shock_scales)
    expected[:4] = innovation
    expected[23] = history[0]
    expected[0] += history[0]
    expected[1] += history[1]
    expected[[5, 19]] = m.c0.commitment
    expected[17] = float(ratio) * float(m.c0.q)
    expected[18] = cover * m.c0.q - m.e * m.c0.commitment / m.loss
    opening = x[0][0]
    initial = ck.peak(t.s - opening, t.s - expected,
                      opening[0] - opening[23] - innovation[0],
                      opening[1] - history[1] - innovation[1],
                      opening[18] + m.e * opening[19] / m.loss - cover * m.c0.q)
    scan['initial'] = initial
    scan['failed'].pop('initial', None)
    if initial > ck.threshold('initial'):
        scan['failed']['initial'] = initial
    return scan


def verify(t, x, v, cover, k, ratio, delta):
    """Return the #545 diagnostics for the high and low opening collateral twins.

    The caller authenticates the #544 cover and announced plan ratio. Delta
    changes pre-innovation states at that same opening. The four-step tree
    retains the original sixteen-branch audit at each stored parent.
    """
    informed._index(k, range(1, 16, 2))
    informed._layout(x, v)
    history = _history(t, delta)
    original = t.s
    reports = []
    try:
        for sign in (int(k), int(k) - 1):
            t.s = root(t, cover, sign, ratio, history)
            rebuilt = arrival.b.states(t, v)
            informed._layout(rebuilt, v)
            for j, (saved, layer) in enumerate(zip(x, rebuilt, strict=True)):
                if sign == k:
                    arrival.rr.close(saved, layer, arrival.b.K['state'])
                else:
                    difference = np.zeros_like(layer)
                    difference[:, 3] = 2. * t.m.p.shock_scales[3] * t.m.p.shock_persistence[3]**j
                    arrival.rr.close(saved - layer, difference, arrival.b.K['state'])
            scan = _audit(t, rebuilt, v, cover, sign, ratio, history)
            limit = t.measure(rebuilt, v)['limit']
            margins = arrival.s.d.margins(t, rebuilt, v)
            require([(r['month'], r['n']) for r in margins] == [(j, 8**j) for j in range(H + 1)],
                    'Every level has a margin report')
            passed = arrival.s.d.accepted(scan, limit) and all(
                not (r['nonpositive'] or r['over']) for r in margins)
            reports.append(dict(sign=sign, scan=scan, limit=limit, passed=bool(passed), margins=margins))
    finally:
        t.s = original
    return reports

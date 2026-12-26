"""#545. Replay the #489 signed trees with a reported inherited plan."""

from pathlib import Path

import numpy as np

from . import delivery_arrival as arrival, delivery_signed_audit as signed
from .record import ROOT, require

H = arrival.H
ck = arrival.ck
DOC = ROOT / 'references/lc_evidence_delivery_informed_verify_20261226.json'
FILES = [*signed.FILES, DOC, Path(__file__).resolve()]


def _index(k, allowed):
    require(isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_))
            and k in allowed, 'Signed opening index')


def _positive(value, label):
    require(isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_)) and np.isfinite(value) and value > 0.,
            label)


def _planned(t, ratio):
    _positive(ratio, 'Positive finite announced plan ratio')
    plan = float(ratio) * float(t.m.c0.q)
    _positive(plan, 'Positive finite opening plan')
    return plan


def root(t, cover, k, ratio):
    """Start from the full-amplitude #489 root and replace just its inherited plan."""
    _index(k, range(16))
    _positive(cover, 'Positive finite opening inventory cover')
    plan = _planned(t, ratio)
    state = arrival.root(t, cover, k, 1.)
    state[17] = plan
    return state


def _layout(x, v):
    require(len(x) == len(v) == H + 1, 'Four transitions and a terminal layer')
    for j, (states, controls) in enumerate(zip(x, v, strict=True)):
        for rows, width in ((states, 27), (controls, 32)):
            require(isinstance(rows, np.ndarray) and rows.shape == (8**j, width)
                    and rows.dtype.kind in 'fiu' and np.isfinite(rows).all(),
                    'Complete finite state and control layers')


def _audit(t, x, v, cover, k, ratio):
    m = t.m
    expected = signed._opening(t, cover, k)
    expected[17] = float(ratio) * float(m.c0.q)
    opening = x[0][0]
    initial = ck.peak(t.s - opening, t.s - expected,
                      opening[18] + m.e * opening[19] / m.loss - cover * m.c0.q)
    maximum, minimum = dict(initial=initial), {}
    branches = 0
    plan_error = 0.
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
            inherited = children[:, 17].reshape(len(state), 8)
            error = ck.peak(inherited - decision['planned'][:, None])
            plan_error = max(plan_error, error)
            ck.combine(maximum, dict(transition=error,
                                     shock=signed._innovation_error(m, state, children)))
            errors, room = ck.parent(t, state, decision, children, v[j + 1][block], j + 1 == H)
            ck.combine(maximum, errors)
            ck.combine(minimum, room, True)
            branches += 16 * len(state)
    require(branches == 16 * (8**H - 1) // 7, 'Full dynamic branch count')
    return dict(failed={key: value for key, value in maximum.items() if not value <= ck.threshold(key)},
                bad={key: value for key, value in minimum.items() if not value > 0.},
                minimum=min(minimum.values()), raw=maximum['raw'], scaled=maximum['scaled'],
                initial=initial, branches=branches, plan_inherited=plan_error)


def verify(t, x, v, cover, k, ratio):
    """Rebuild and audit the positive and negative opening twins with shared controls.

    The caller supplies the same stock cover as #489 and the positive plan ratio
    for this witness. Source and bulletin chronology checks belong to #544.
    """
    _index(k, range(1, 16, 2))
    _layout(x, v)
    original = t.s
    reports = []
    try:
        for sign in (int(k), int(k) - 1):
            t.s = root(t, cover, sign, ratio)
            rebuilt = arrival.b.states(t, v)
            _layout(rebuilt, v)
            for j, (saved, layer) in enumerate(zip(x, rebuilt, strict=True)):
                if sign == k:
                    arrival.rr.close(saved, layer, arrival.b.K['state'])
                else:
                    delta = np.zeros_like(layer)
                    delta[:, 3] = 2. * t.m.p.shock_scales[3] * t.m.p.shock_persistence[3]**j
                    arrival.rr.close(saved - layer, delta, arrival.b.K['state'])
            scan = _audit(t, rebuilt, v, cover, sign, ratio)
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

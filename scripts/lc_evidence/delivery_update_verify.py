"""#551. Verify the plan-announcement forest and all of its collateral histories."""

from pathlib import Path

import numpy as np

from . import delivery_informed_verify as informed
from .record import ROOT, require

H, ck = informed.H, informed.ck
arrival, signed = informed.arrival, informed.signed
DOC = ROOT / 'references/lc_evidence_delivery_update_verify_20261226.json'
FILES = [*informed.FILES, DOC, Path(__file__).resolve()]
BLOCK = 120


def _offsets(rho, sigma):
    """Subtract these from the all-high state to recover every collateral history."""
    result = [np.array([2. * sigma, 0.])]
    for _ in range(H):
        inherited = rho * result[-1]
        result.append(np.column_stack((inherited + 2. * sigma, inherited)).ravel())
    return result


def _shift(states, offset):
    shifted = states.copy()
    shifted[..., 3] -= offset
    return shifted


def _prefix(t, x, v, j, offsets, rho, sigma):
    """Trace the old holdings and other inherited states through the announcement date."""
    m = t.m
    opening = x[0][0]
    expected_shocks = m.eps[1::2] * np.asarray(m.p.shock_scales)
    indices = np.flatnonzero(abs(expected_shocks - opening[:4]).max(axis=1) <= ck.threshold('initial'))
    require(len(indices) == 1, 'Original high-collateral signed opening')
    cover = (opening[18] + m.e * opening[19] / m.loss) / m.c0.q
    informed._positive(cover, 'Original stock cover')
    informed._positive(opening[17], 'Original inherited plan')
    expected = signed._opening(t, cover, 2 * int(indices[0]) + 1)
    expected[17] = opening[17]
    error = ck.peak(opening - expected)
    for k in range(j):
        representative = x[k + 1].reshape(len(x[k]), 8, 27)
        for offset in offsets[k]:
            state = _shift(x[k], offset)
            decisions = t.allocation(state, v[k])
            full = ck.timed.transition(t, state, decisions)
            high = _shift(representative, rho * offset)
            low = _shift(high, 2. * sigma)
            error = max(error, ck.peak(full - t.m.successors(state, decisions),
                                       full[:, 1::2] - high, full[:, ::2] - low))
    return error


def _scan(t, X, V, j, offsets, rho, initial):
    maximum, minimum = dict(initial=initial), {}
    full_branches = 0
    for k, (states, policy) in enumerate(zip(X[:-1], V[:-1], strict=True), j):
        level = k - j
        children = X[level + 1].reshape(len(states), 8, 27)
        choices = V[level + 1].reshape(len(states), 8, 32)
        ck.combine(maximum, dict(shock=signed._innovation_error(t.m, states, X[level + 1])))
        shifts = offsets[k]
        count = len(states) * len(shifts)
        for start in range(0, count, BLOCK):
            rows, histories = np.divmod(np.arange(start, min(start + BLOCK, count)), len(shifts))
            offset = shifts[histories]
            state = _shift(states[rows], offset)
            decision, errors, room, *_ = ck.credit.controls(t, state, policy[rows])
            ck.combine(maximum, errors)
            ck.combine(minimum, room, True)
            # For each earlier history, this is its own high successor. The
            # original parent check reconstructs and tests all sixteen children,
            # including worker terminal conditions when these are the last children.
            kept = _shift(children[rows], rho * offset[:, None])
            ck.combine(maximum, dict(transition=ck.peak(kept[:, :, 17] - decision['planned'][:, None])))
            errors, room = ck.parent(t, state, decision, kept.reshape(-1, 27),
                                     choices[rows].reshape(-1, 32), k + 1 == H)
            ck.combine(maximum, errors)
            ck.combine(minimum, room, True)
            full_branches += 16 * len(state)
    branches = 16 * sum(len(rows) for rows in X[:-1])
    require(full_branches == sum(2 * 16**k for k in range(j + 1, H + 1)),
            'Every collateral history and successor is required')
    return dict(failed={key: value for key, value in maximum.items() if not value <= ck.threshold(key)},
                bad={key: value for key, value in minimum.items() if not value > 0.},
                raw=maximum['raw'], scaled=maximum['scaled'], minimum=min(minimum.values()),
                initial=initial, branches=branches, full_branches=full_branches,
                opening_histories=len(X[0]) * len(offsets[j]))


def verify(t, x, v, X, V, j, ratio):
    """Replay a truncated #550 forest with the unchanged #441 kernel and bounds.

    x and v are the authenticated #544 representative tree. X and V start at
    absolute layer j and end at H. This checks conditional optimality from j;
    objectives for the earlier decisions and bulletin timing belong to the caller.
    """
    informed._index(j, (1, 2))
    informed._positive(ratio, 'Positive finite published plan ratio')
    informed._layout(x, v)
    require(len(X) == len(V) == H + 1 - j, 'Complete updated forest at the old terminal date')
    for k, (states, controls) in enumerate(zip(X, V, strict=True), j):
        for rows, width in ((states, 27), (controls, 32)):
            require(isinstance(rows, np.ndarray) and rows.shape == (8**k, width)
                    and rows.dtype.kind == 'f' and np.isfinite(rows).all(),
                    'Complete finite update layers in representative path order')
    expected = x[j].astype(float, copy=True)
    expected[:, 17] = float(ratio) * expected[:, 4]
    require(np.isfinite(expected[:, 17]).all() and (expected[:, 17] > 0.).all(),
            'Positive finite inherited production and updated plan')
    rho = float(t.m.p.shock_persistence[3])
    sigma = float(t.m.p.shock_scales[3])
    require(np.isfinite(rho) and rho >= 0. and np.isfinite(sigma) and sigma > 0.,
            'Original nonnegative collateral persistence and positive loading')
    offsets = _offsets(rho, sigma)
    prefix = _prefix(t, x, v, j, offsets, rho, sigma)
    initial = max(prefix, ck.peak(X[0] - expected))
    scan = _scan(t, X, V, j, offsets, rho, initial)
    limit = float(t.measure(X, V)['limit'])
    margins = arrival.s.d.margins(t, X, V)
    require([(r['month'], r['n']) for r in margins] == [(k - j, 8**k) for k in range(j, H + 1)],
            'Every representative layer has its original margin report')
    passed = arrival.s.d.accepted(scan, limit) and all(not (r['nonpositive'] or r['over']) for r in margins)
    return dict(passed=bool(passed), scan=scan, limit=limit, margins=margins)

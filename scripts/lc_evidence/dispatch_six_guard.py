"""#628. Audit one six-step continuation from an authenticated frozen successor."""

from pathlib import Path

import numpy as np

from . import dispatch_long_guard as prior
from .record import require


screen = prior.screen
FILES = list(dict.fromkeys([*prior.FILES, *screen.arrival.s.d.FILES,
                            Path(__file__).resolve()]))
H = 6
BRANCHES = 16 * sum(8**j for j in range(H))
peak, combine = prior.peak, prior.combine
REPLAY_BATCH = 768


def _layout(x, v):
    require(len(x) == len(v) == H + 1, 'Six transitions and a terminal layer')
    for j, (states, controls) in enumerate(zip(x, v, strict=True)):
        for rows, width in ((states, 27), (controls, 32)):
            require(rows.shape == (8**j, width) and rows.dtype.kind in 'fiu'
                    and np.isfinite(rows).all(), 'Complete finite state and control layers')


def _replay(t, x, v, parent_gap, rho):
    """Rebuild states in child order and compare at the original state cutoff."""
    cutoff = screen.arrival.b.K['state']
    states = [t.s[None].copy()]
    replay_error = 0.
    for j, (saved, control) in enumerate(zip(x, v, strict=True)):
        current = states[j]
        if j < H:
            successor = np.empty((8 * len(current), t.ns), dtype=np.result_type(current, control, float))
        for i in range(0, len(saved), REPLAY_BATCH):
            end = min(i + REPLAY_BATCH, len(saved))
            state, policy = current[i:end], control[i:end]
            difference = saved[i:end] - state
            if parent_gap:
                difference[:, 3] -= parent_gap * rho**(j + 1)
            screen.arrival.rr.close(difference, 0., cutoff)
            replay_error = max(replay_error, peak(difference))
            if j < H:
                nxt = t.move(state, t.allocation(state, policy))
                require(nxt.shape == (len(state), 8, t.ns), 'Eight ordered successors per parent')
                successor[8 * i:8 * end] = nxt.reshape(-1, t.ns)
        if j < H:
            states.append(successor)
    return states, replay_error


def _check(t, states, controls, sign, replay_error):
    maxima = dict(state_replay=replay_error)
    minima, branches = {}, 0
    for j, (a, b) in enumerate(zip(states, controls, strict=True)):
        terminal = j == H
        width = 768 if terminal else 80
        for i in range(0, len(a), width):
            state, policy = a[i:i + width], b[i:i + width]
            z, errors, low, *_ = screen.accounts.controls(t, state, policy)
            combine(maxima, errors)
            combine(minima, low, True)
            if terminal:
                combine(maxima, screen.leaf.leaf(t, state, policy, z))
                continue
            children = slice(8 * i, 8 * (i + len(state)))
            y, u = states[j + 1][children], controls[j + 1][children]
            errors, low = screen.parent(t, state, z, y, u, j + 1 == H)
            errors.update(transition_plan=peak(y[:, 17].reshape(-1, 8) - z['planned'][:, None]),
                          shock_all=screen.signed._innovation_error(t.m, state, y))
            combine(maxima, errors)
            combine(minima, low, True)
            branches += 16 * len(state)

    require(branches == BRANCHES, 'Every continuation branch of the six-step child')
    threshold = screen.ck.threshold
    failed = {k: v for k, v in maxima.items() if v > threshold(prior.STATE_ROWS.get(k, k))}
    bad = {k: v for k, v in minima.items() if v <= 0.}
    limit = t.measure(states, controls)['limit']
    require(np.isfinite(limit), 'Finite child convergence check')
    margins = screen.arrival.s.d.margins(t, states, controls)
    passed = (limit <= threshold('raw') and not failed and not bad
              and not any(row['nonpositive'] or row['over'] for row in margins))
    return dict(sign=int(sign), passed=bool(passed), branches=branches, maxima=maxima, minima=minima,
                failed=failed, bad=bad, limit=limit, margins=margins)


def child(t, x, v, opening, parent_sign):
    """Audit both parent signs using one stored child and the original d5 gates.

    As in #619, the caller authenticates the unchanged high-parent successor,
    installs identity or both, and separately checks the frozen outer parent.
    The first child state is one period after the parent sign was drawn.
    """
    _layout(x, v)
    screen.old.informed._index(parent_sign, range(1, 16, 2))
    opening = np.asarray(opening)
    require(opening.shape == (27,) and opening.dtype.kind in 'fiu' and np.isfinite(opening).all()
            and np.array_equal(x[0][0], opening), 'Exact inherited child opening')
    require(not hasattr(t.m, 'guard_rho'), 'Use the original #619 inventory equations')
    screen.timed.center(t)
    sigma, rho = t.m.p.shock_scales[3], t.m.p.shock_persistence[3]
    require(np.isfinite([sigma, rho]).all() and sigma > 0. and rho >= 0., 'Collateral transition law')
    original, result = t.s, []
    try:
        for sign, parent_gap in ((parent_sign, 0.), (parent_sign - 1, 2. * sigma)):
            t.s = opening.astype(np.result_type(opening, float))
            if parent_gap:
                t.s[3] -= parent_gap * rho
            states, replay_error = _replay(t, x, v, parent_gap, rho)
            result.append(_check(t, states, v, sign, replay_error))
            del states
    finally:
        t.s = original
    return result

"""#619. Audit one five-step continuation from an authenticated parent successor."""
from pathlib import Path

import numpy as np

from . import dispatch_screen as screen
from .record import require


FILES = [*screen.FILES, Path(__file__).resolve()]
H = 5
BRANCHES = 16 * sum(8**j for j in range(H))
peak, combine = screen.peak, screen.combine
STATE_ROWS = dict(state_replay='transition', transition_plan='transition',
                  shock_all='shock', paid_carry='transition')


def _check(t, states, controls, sign, replay_error):
    maxima = dict(state_replay=replay_error)
    minima, branches = {}, 0
    for j, (a, b) in enumerate(zip(states, controls, strict=True)):
        width = 768 if j == H else 80
        for i in range(0, len(a), width):
            state, policy = a[i:i + width], b[i:i + width]
            z, errors, low, *_ = screen.accounts.controls(t, state, policy)
            combine(maxima, errors)
            combine(minima, low, True)
            if j == H:
                combine(maxima, screen.leaf.leaf(t, state, policy, z))
                continue
            sub = slice(8 * i, 8 * (i + len(state)))
            y, u = states[j + 1][sub], controls[j + 1][sub]
            errors, low = screen.parent(t, state, z, y, u, j + 1 == H)
            errors.update(transition_plan=peak(y[:, 17].reshape(-1, 8) - z['planned'][:, None]),
                          shock_all=screen.signed._innovation_error(t.m, state, y))
            combine(maxima, errors)
            combine(minima, low, True)
            branches += len(state) * 16

    require(branches == BRANCHES, 'Every continuation branch of the five-step child')
    threshold = screen.ck.threshold
    failed = {k: v for k, v in maxima.items() if v > threshold(STATE_ROWS.get(k, k))}
    bad = {k: v for k, v in minima.items() if v <= 0.}
    limit = t.measure(states, controls)['limit']
    require(np.isfinite(limit), 'Finite child convergence check')
    margins = screen.arrival.s.d.margins(t, states, controls)
    passed = (limit <= threshold('raw') and not failed and not bad
              and not any(r['nonpositive'] or r['over'] for r in margins))
    return dict(sign=int(sign), passed=bool(passed), branches=branches, maxima=maxima, minima=minima,
                failed=failed, bad=bad, limit=limit, margins=margins)


def child(t, x, v, opening, parent_sign):
    """Replay the same five-step child policy from the two signed parent versions.

    The caller authenticates the parent transition and installs identity or both.
    Opening is the unchanged positive-collateral successor of the odd parent sign.
    Each stored parent expands to 16 local outcomes. The existing paired audit
    checks that its eight negative-collateral twins can share the stored controls.
    """
    screen.signed._layout(x, v)
    screen.old.informed._index(parent_sign, range(1, 16, 2))
    opening = np.asarray(opening)
    require(opening.shape == (27,) and opening.dtype.kind in 'fiu' and np.isfinite(opening).all()
            and np.array_equal(x[0][0], opening), 'Exact inherited child opening')
    screen.timed.center(t)  # Check the registered sign order, equal weights and paired model.
    sigma, rho = t.m.p.shock_scales[3], t.m.p.shock_persistence[3]
    require(np.isfinite([sigma, rho]).all() and sigma > 0. and rho >= 0., 'Collateral transition law')
    correction = np.zeros(27)
    cutoff = screen.arrival.b.K['state']
    original, result = t.s, []
    try:
        for sign in (parent_sign, parent_sign - 1):
            low = sign != parent_sign
            correction[3] = 2. * sigma * rho if low else 0.
            t.s = opening - correction if low else opening.copy()
            states = screen.arrival.b.states(t, v)
            replay_error = 0.
            for j, (saved, state) in enumerate(zip(x, states, strict=True)):
                correction[3] = 2. * sigma * rho**(j + 1) if low else 0.
                difference = saved - state - correction
                screen.arrival.rr.close(difference, 0., cutoff)
                replay_error = max(replay_error, peak(difference))
            result.append(_check(t, states, v, sign, replay_error))
    finally:
        t.s = original
    return result

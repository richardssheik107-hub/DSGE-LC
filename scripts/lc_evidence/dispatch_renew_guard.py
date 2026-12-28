"""#670. Recheck one projected six-step continuation of the #654 pair-four root.

The caller authenticates the inherited positive representative and checks
the frozen outer root separately. Signs 9 and 8 refer to that outer root.
"""
from pathlib import Path

import numpy as np

from . import dispatch_six_guard as prior, dispatch_terminal_guard as terminal
from . import dispatch_terminal_parallel as projection
from .record import require


FILES = list(dict.fromkeys([*prior.FILES, *terminal.FILES, *projection.FILES, Path(__file__).resolve()]))
screen, combine, peak = terminal.screen, terminal.combine, terminal.peak
H, BRANCHES = prior.H, prior.BRANCHES
SIGNS = (9, 8)


def _check(t, states, controls, sign, replay_error, opening):
    """Apply the #628 dynamic gates, switching only the final W face to #422."""
    threshold = screen.ck.threshold
    maximum = dict(initial=peak(states[0][0]-opening, t.s-opening), state_replay=replay_error)
    minimum, branches, bindings = {}, 0, 0
    for j, (layer, policy) in enumerate(zip(states, controls, strict=True)):
        width = 768 if j == H else 80
        for start in range(0, len(layer), width):
            stop = min(start+width, len(layer))
            x, v = layer[start:stop], policy[start:stop]
            z, errors, low, *_ = screen.accounts.controls(t, x, v)
            combine(maximum, errors)
            if j == H:
                # Count only the stored representatives, not the 16-way twins.
                room = terminal.worker.slack(t.m, z)
                bindings += int((abs(room) <= threshold('raw')).sum())
                errors, low = terminal._leaf(t, x, v, z, low)
                combine(maximum, errors)
            combine(minimum, low, True)
            if j == H:
                continue
            sub = slice(8*start, 8*stop)
            y, u = states[j+1][sub], controls[j+1][sub]
            # At H-1 the current decision remains strict. Only the 16
            # successor decisions are checked with the terminal projection.
            errors, low = terminal._parent(t, x, z, y, u, j+1 == H)
            errors.update(transition_plan=peak(y[:, 17].reshape(-1, 8)-z['planned'][:, None]),
                          shock_all=screen.signed._innovation_error(t.m, x, y))
            combine(maximum, errors)
            combine(minimum, low, True)
            branches += 16*len(x)

    require(branches == BRANCHES and set(terminal.leaf.WORKER_KEYS) <= maximum.keys()
            and all(np.isfinite(v) and v >= 0. for v in maximum.values())
            and all(np.isfinite(v) for v in minimum.values()), 'Complete projected continuation checks')
    failed = {k: v for k, v in maximum.items() if v > threshold(prior.prior.STATE_ROWS.get(k, k))}
    bad = {k: v for k, v in minimum.items() if v <= 0.}
    limit = float(t.measure(states, controls)['limit'])
    margins = screen.arrival.s.d.margins(t, states, controls)
    require(np.isfinite(limit) and limit >= 0. and len(margins) == H+1
            and all((row['month'], row['n']) == (j, 8**j) and np.isfinite(list(row.values())).all()
                    for j, row in enumerate(margins)), 'Full finite child norm and layer margins')
    passed = (limit <= threshold('raw') and not failed and not bad
              and not any(row['nonpositive'] or row['over'] for row in margins))
    return dict(sign=sign, fraction=1., branches=branches, passed=bool(passed), failed=failed, bad=bad,
                maxima=maximum, minima=minimum, limit=limit, margins=margins, worker_binding=bindings)


def verify(t, x, v):
    """Return two independent judgments in parent-sign order and restore t.s."""
    require(all(isinstance(layers, (tuple, list)) and all(isinstance(a, np.ndarray) for a in layers)
                for layers in (x, v)), 'Saved child state and control arrays')
    prior._layout(x, v)
    original = t.s
    require(isinstance(original, np.ndarray) and original.shape == (27,)
            and original.dtype.kind in 'fiu' and np.isfinite(original).all()
            and np.array_equal(x[0][0], original), 'Exact inherited positive child opening')
    m = t.m
    require((t.ix, t.mode, t.closure, t.ns, t.nu) == (1, 'near', 'worker', 27, 32)
            and t.lam == 1. and not t.extra and m.e == m.late == .25 and m.title_excluded == 0.
            and m.pickup_r == .5*m.e*(1.-m.late) and m.flex_k == m.u and not hasattr(m, 'guard_rho')
            and getattr(t.residual, '__module__', None) == projection.__name__
            and getattr(t.residual, '__qualname__', None) == 'terminal.<locals>.terminal_residual',
            'Original full BOTH arm and projected worker leaf')
    screen.timed.center(t)
    sigma, rho = m.p.shock_scales[3], m.p.shock_persistence[3]
    require(np.isfinite([sigma, rho]).all() and sigma > 0. and rho >= 0., 'Collateral transition law')
    checks = []
    try:
        for sign, parent_gap in zip(SIGNS, (0., 2.*sigma), strict=True):
            opening = original.astype(np.result_type(original, float), copy=True)
            opening[3] -= parent_gap*rho
            t.s = opening.copy()
            # _replay subtracts the parent gap times rho**(j+1) at level j.
            states, error = prior._replay(t, x, v, parent_gap, rho)
            checks.append(_check(t, states, v, sign, error, opening))
            del states
    finally:
        t.s = original
    return checks

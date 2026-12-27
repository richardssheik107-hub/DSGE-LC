"""#638. Audit the original dispatch tree with only the #422 worker leaf changed."""

from pathlib import Path

import numpy as np

from . import dispatch_screen as screen, dispatch_terminal_leaf as leaf, live_worker_verify as worker
from .record import require


FILES = list(dict.fromkeys([*screen.FILES, *leaf.FILES, *worker.FILES, *screen.arrival.s.d.FILES,
                            Path(__file__).resolve()]))
H = 6
BRANCHES = 16 * sum(8**j for j in range(H))
ALIASES = dict(transition_plan='transition', shock_all='shock', paid_carry='transition')
peak, combine = screen.peak, screen.combine


def _layout(x, v):
    require(len(x) == len(v) == H + 1, 'Complete six-step #636 tree')
    for j, (state, control) in enumerate(zip(x, v, strict=True)):
        for a, width in ((state, 27), (control, 32)):
            require(a.shape == (8**j, width) and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
                    'Complete finite signed layers')


def _states(t, x, v, gap):
    """Rebuild in bounded blocks so the two signed copies never coexist."""
    rho = t.m.p.shock_persistence[3]
    tolerance = screen.arrival.b.K['state']
    states = [t.s[None].copy()]
    for j, (saved, control) in enumerate(zip(x, v, strict=True)):
        current = states[j]
        if j < H:
            successor = np.empty((8 * len(current), t.ns), dtype=np.result_type(current, control, float))
        for i in range(0, len(current), 768):
            stop = min(i + 768, len(current))
            state, policy = current[i:stop], control[i:stop]
            difference = saved[i:stop] - state
            if gap:
                difference[:, 3] -= gap * rho**j
            screen.arrival.rr.close(difference, 0., tolerance)
            if j < H:
                child = t.move(state, t.allocation(state, policy))
                require(child.shape == (len(state), 8, t.ns), 'Eight stored children per parent')
                successor[8*i:8*stop] = child.reshape(-1, t.ns)
        if j < H:
            states.append(successor)
    return states


def _leaf(t, x, v, z, minima):
    """Remove only W's leaf bound from the strict minimum, keeping its own KKT audit."""
    margins = screen.accounts.detail(t, x, z)['margins']
    room = worker.slack(t.m, z)
    strict = worker.strict(margins, room, minima['strict'])
    return leaf.leaf(t, x, v, z), dict(minima, strict=strict)


def _parent(t, x, z, states, controls, terminal):
    # The original dynamic audit still prices all 16 children, including at H-1.
    errors, minima = screen.parent(t, x, z, states, controls, False)
    if terminal:
        expanded = screen.timed.transition(t, x, z).reshape(-1, t.ns)
        policy = np.repeat(controls, 2, axis=0)
        require(len(expanded) == len(policy) == 16 * len(x), 'All sixteen terminal successors')
        allocation = t.allocation(expanded, policy)
        terminal_errors, minima = _leaf(t, expanded, policy, allocation, minima)
        combine(errors, terminal_errors)
    return errors, minima


def _check_sign(t, states, controls, key, sign):
    m = t.m
    expected = screen.signed._opening(t, key['cover'], sign)
    expected[[0, 23]] += key['delta'][0]
    expected[1] += key['delta'][1]
    expected[17] = key['ratio'] * m.c0.q
    reserved = m.e * m.c0.commitment / m.loss + m.pickup_r * m.c0.commitment
    expected[18] = key['cover'] * m.c0.q - reserved
    opening = states[0][0]
    maximum = dict(initial=peak(t.s - opening, opening - expected,
                                opening[18] + reserved - key['cover'] * m.c0.q))
    minimum, branches, bindings = {}, 0, 0
    threshold = screen.ck.threshold
    for j, (state_layer, control_layer) in enumerate(zip(states, controls, strict=True)):
        width = 768 if j == H else 80
        for i in range(0, len(state_layer), width):
            stop = min(i + width, len(state_layer))
            x, v = state_layer[i:stop], control_layer[i:stop]
            z, errors, low, *_ = screen.accounts.controls(t, x, v)
            combine(maximum, errors)
            if j == H:
                bindings += int((abs(worker.slack(m, z)) <= threshold('raw')).sum())
                errors, low = _leaf(t, x, v, z, low)
                combine(maximum, errors)
            combine(minimum, low, True)
            if j == H:
                continue
            sub = slice(8*i, 8*stop)
            y, u = states[j + 1][sub], controls[j + 1][sub]
            errors, low = _parent(t, x, z, y, u, j + 1 == H)
            errors.update(transition_plan=peak(y[:, 17].reshape(-1, 8) - z['planned'][:, None]),
                          shock_all=screen.signed._innovation_error(m, x, y))
            combine(maximum, errors)
            combine(minimum, low, True)
            branches += 16 * len(x)

    require(branches == BRANCHES and all(np.isfinite(list(d.values())).all() for d in (maximum, minimum)),
            'Complete original branch and account coverage')
    failed = {k: value for k, value in maximum.items() if value > threshold(ALIASES.get(k, k))}
    bad = {k: value for k, value in minimum.items() if value <= 0.}
    limit = t.measure(states, controls)['limit']
    require(np.isfinite(limit), 'Finite six-step convergence check')
    margins = screen.arrival.s.d.margins(t, states, controls)
    passed = (limit <= threshold('raw') and not failed and not bad
              and not any(a['nonpositive'] or a['over'] for a in margins))
    return dict(sign=int(sign), fraction=1., branches=branches, passed=bool(passed), failed=failed, bad=bad,
                maxima=maximum, minima=minimum, limit=limit, margins=margins, worker_binding=bindings)


def verify(t, x, v, key):
    """Replay the #636 both roots. The caller installs the new leaf equation only."""
    _layout(x, v)
    screen.old.informed._index(key['sign'], range(1, 16, 2))
    m = t.m
    require((t.ix, t.mode, t.closure, t.ns, t.nu) == (1, 'near', 'worker', 27, 32)
            and m.title_excluded == 0. and m.pickup_r == .5 * m.e * (1. - m.late)
            and m.flex_k == m.u and not hasattr(m, 'guard_rho'), 'Original #636 both dispatch regime')
    screen.timed.center(t)
    original, results = t.s, []
    try:
        for sign in (key['sign'], key['sign'] - 1):
            state = screen.old.root(t, key['cover'], sign, key['ratio'], key['delta'])
            t.s = screen.model.opening(m, state)
            gap = 0. if sign == key['sign'] else 2. * m.p.shock_scales[3]
            rebuilt = _states(t, x, v, gap)
            results.append(_check_sign(t, rebuilt, v, key, sign))
            del rebuilt
    finally:
        t.s = original
    return results

"""#618. Verify eight re-planned four-step subtrees below a frozen root."""
from pathlib import Path

import numpy as np

from . import dispatch_screen as screen
from .record import require


FILES = [*screen.FILES, Path(__file__).resolve()]
H = 5
BRANCHES = 16 * sum(8**j for j in range(1, H))
peak, combine = screen.peak, screen.combine


def _root_transition(t, x, z, states, choices):
    """Expand the frozen decision's physical and financial links to its first children."""
    m = t.m
    expanded = screen.timed.transition(t, x, z)
    stored = states.reshape(1, 8, t.ns)
    policies = np.repeat(choices, 2, axis=0)
    require(expanded.shape == (1, 16, t.ns) and len(policies) == 16, 'Full root support')
    future, errors, low, pay, margin, _ = screen.accounts.controls(t, expanded[0], policies)
    realized = future['spot'] - z['forward'][0]
    pair_states = expanded[:, 1::2] - expanded[:, ::2]
    pair_states[:, :, 3] -= 2. * m.p.shock_scales[3]
    errors.update(
        transfer=peak(pay - z['h'][0] * realized[:, None]),
        inherited=peak(stored[:, :, 14:16] - z['h'][:, None, :2],
                       stored[:, :, 16] - z['forward'][:, None]),
        stock_link=peak(stored[:, :, 18] - z['inv'][:, None]),
        transition=peak(expanded - m.successors(x, z), expanded[:, 1::2] - stored),
        paired_state=peak(pair_states),
        queue=peak(expanded[:, 1::2, [0, 23, 24]] - stored[:, :, [0, 23, 24]]),
        shock=peak((stored[:, :, 0] - stored[:, :, 23]) / m.now - m.primitive[0] * m.eps[None, 1::2, 0]),
        pair=peak(*(a[::2] - a[1::2] for k, a in future.items() if k != 'collateral'),
                  np.maximum(0., margin[1::2] - margin[::2])),
        paid_carry=peak(future['held_old'] - z['held'][0]),
    )
    return errors, low


def _check_sign(t, states, policies, key, sign, replay_error):
    m = t.m
    expected = screen.signed._opening(t, key['cover'], sign)
    expected[[0, 23]] += key['delta'][0]
    expected[1] += key['delta'][1]
    expected[17] = key['ratio'] * m.c0.q
    reserve = (1. - m.title_excluded * m.tau) * m.e * m.c0.commitment / m.loss
    paid = (1. - m.title_excluded) * m.pickup_r * m.c0.commitment
    expected[18] = key['cover'] * m.c0.q - reserve - paid
    opening = states[0][0]
    measured = opening[18] + reserve + paid
    maxima = dict(initial=peak(opening - t.s, opening - expected, measured - key['cover'] * m.c0.q),
                  state_replay=replay_error)
    minima, branches = {}, 0
    for j, (a, b) in enumerate(zip(states, policies, strict=True)):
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
            children, actions = states[j + 1][sub], policies[j + 1][sub]
            if j == 0:
                errors, low = _root_transition(t, state, z, children, actions)
            else:
                errors, low = screen.parent(t, state, z, children, actions, j + 1 == H)
                branches += len(state) * 16
            errors.update(transition_plan=peak(children[:, 17].reshape(-1, 8) - z['planned'][:, None]),
                          shock_all=screen.signed._innovation_error(m, state, children))
            combine(maxima, errors)
            combine(minima, low, True)

    require(branches == BRANCHES, 'Every dynamic child and collateral twin')
    threshold = screen.ck.threshold
    names = dict(transition_plan='transition', shock_all='shock', paid_carry='transition',
                 state_replay='transition', paired_state='pair')
    failed = {k: v for k, v in maxima.items() if v > threshold(names.get(k, k))}
    bad = {k: v for k, v in minima.items() if v <= 0.}
    # The number of remaining layers determines the terminal flag in measure.
    measure = t.measure(states[1:], policies[1:])
    require(np.isfinite(measure['limit']), 'Finite future-only convergence check')
    margins = screen.arrival.s.d.margins(t, states, policies)
    passed = (measure['limit'] <= threshold('raw') and not failed and not bad
              and not any(r['nonpositive'] or r['over'] for r in margins))
    return dict(sign=int(sign), passed=bool(passed), branches=branches, root_branches=16,
                maxima=maxima, minima=minima, failed=failed, bad=bad, limit=measure['limit'],
                margins=margins)


def future(t, X, V, key):
    """Replay signed children; the caller authenticates the frozen root and audits its Euler rows.

    The full-amplitude identity or both regime must already be installed. X and V
    use the high initial collateral sign and original contiguous child ordering.
    For each initial sign, every stored parent expands to 16 for the audit. Only
    the eight positive-collateral children carry stored descendant controls.
    Negative children use the same policy; local collateral dominance and matching
    non-collateral states and allocations justify the reduction, layer by layer.
    """
    screen.signed._layout(X, V)
    screen.old.informed._index(key['sign'], range(1, 16, 2))
    original = t.s
    cutoff = screen.arrival.b.K['state']
    screen.arrival.rr.close(X[0][0], original, cutoff)
    rows = []
    try:
        for sign in (key['sign'], key['sign'] - 1):
            raw = screen.old.root(t, key['cover'], sign, key['ratio'], key['delta'])
            t.s = screen.model.opening(t.m, raw)
            states = screen.arrival.b.states(t, V)
            replay_error = 0.
            for j, (saved, state) in enumerate(zip(X, states, strict=True)):
                difference = saved - state
                if sign != key['sign']:
                    difference[:, 3] -= (2. * t.m.p.shock_scales[3] * t.m.p.shock_persistence[3]**j)
                screen.arrival.rr.close(difference, np.zeros_like(difference), cutoff)
                replay_error = max(replay_error, peak(difference))
            rows.append(_check_sign(t, states, V, key, sign, replay_error))
    finally:
        t.s = original
    return rows

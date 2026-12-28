"""#670. Compare the original and renewed continuations of the frozen #654 root."""
from pathlib import Path

import numpy as np

from . import dispatch_roll_root as root, dispatch_row_support as support
from .record import require


screen = root.screen
rows = support.route.report.review.rows
FILES = list(dict.fromkeys([*root.FILES, *support.FILES, Path(__file__).resolve()]))
SIGNS = (9, 8)
LOCAL = (*rows.GROUPS['static'], *rows.GROUPS['capacity'])


def _real(a, shape):
    require(isinstance(a, np.ndarray) and a.shape == shape and a.dtype.kind == 'f'
            and np.isfinite(a).all(), 'Complete finite frozen-root support')
    return a


def _layout(t, x, v, v0s):
    require(len(x) == len(v) == 7, 'Original six-step parent')
    for trees, width in ((x, 27), (v, 32)):
        for j, layer in enumerate(trees):
            require(isinstance(layer, np.ndarray) and layer.shape == (8**j, width)
                    and layer.dtype.kind == 'f', 'Original full parent layout')
            if j <= 1:
                _real(layer, (8**j, width))
    _real(v0s, (8, 32))
    m = t.m
    require((t.ix, t.mode, t.closure, t.ns, t.nu) == (1, 'near', 'worker', 27, 32)
            and m.title_excluded == 0. and m.pickup_r == .5*m.e*(1.-m.late)
            and m.flex_k == m.u and not hasattr(m, 'guard_rho'), 'Original #654 BOTH context')
    screen.timed.center(t)
    screen.arrival.rr.close(_real(t.s, (27,)), x[0][0], root.STATE)
    initial = [x[0][0, 0]-x[0][0, 23], *x[0][0, 2:4]]
    shock = np.asarray(m.p.shock_scales)
    # Material history contains a fitted opening offset and was signed by #654.
    screen.arrival.rr.close(initial, (m.eps[SIGNS[0]]*shock)[[0, 2, 3]], root.STATE)


def _context(t, opening, saved, control, sign):
    m = t.m
    sigma, rho = m.p.shock_scales[3], m.p.shock_persistence[3]
    shift = 0. if sign == SIGNS[0] else 2.*sigma
    x = opening.copy()
    x[:, 3] -= shift
    z, maxima, minima, *_ = screen.accounts.controls(t, x, control)
    y = _real(screen.timed.transition(t, x, z), (1, 16, 27))[0]
    kept = _real(t.move(x, z), (1, 8, 27))[0]
    expected = saved.copy()
    expected[:, 3] -= shift*rho
    pairs = np.zeros_like(kept)
    pairs[:, 3] = 2.*sigma
    state_errors = dict(
        transition=screen.peak(kept-y[1::2], y-_real(m.successors(x, z), (1, 16, 27))[0]),
        state_replay=screen.peak(kept-expected),
        sibling_collateral=screen.peak(y[1::2]-y[::2]-pairs),
        shock_all=screen.signed._innovation_error(m, x, kept),
    )
    require(max(state_errors.values()) <= root.STATE,
            'Original child order and collateral inheritance')
    screen.combine(maxima, state_errors)
    return x, z, y, kept, maxima, minima


def _evaluate(t, context, v0, next_controls, sign):
    x, z, y, kept, common_max, common_min = context
    maxima, minima = dict(common_max), dict(common_min)
    errors, room = screen.parent(t, x, z, kept, next_controls, False)
    errors['transition_plan'] = screen.peak(kept[:, 17]-z['planned'][0])
    screen.combine(maxima, errors)
    screen.combine(minima, room, True)
    vectors = root._rows(t, x, v0, y, next_controls, errors)
    margins = screen.arrival.s.d.margins(t, [x, kept], [v0, next_controls])
    require([(item['month'], item['n']) for item in margins] == [(0, 1), (1, 8)],
            'Root and immediate successor margins')
    screen.combine(minima, {'net_fee': min(item['net'] for item in margins)}, True)
    aliases = dict(root.ALIASES, state_replay='transition', sibling_collateral='transition')
    failed = {k: a for k, a in maxima.items() if a > screen.ck.threshold(aliases.get(k, k))}
    bad = {k: a for k, a in minima.items() if a <= 0.}
    if any(item['over'] for item in margins):
        failed['debt_over'] = max(-item['min_debt'] for item in margins)
    passed = not failed and not bad and not any(item['nonpositive'] for item in margins)
    return dict(sign=sign, passed=passed, branches=len(y), maxima=maxima, minima=minima,
                failed=failed, bad=bad, **vectors)


def _matrix(t, context, next_controls, proof):
    m = t.m
    _, z, y, _, _, _ = context
    f = t.allocation(y, np.repeat(next_controls, 2, axis=0))
    parent, children = z['consumption'][0, 1], f['consumption'][:, 1]
    scale = np.array([m.p.beta, *([m.marginal_scale]*3)])
    require(np.isfinite(scale).all() and scale.min() > 0. and parent > 0.
            and (children > 0.).all(), 'Positive producer consumption and scaling')
    discount = m.p.beta*(parent/children)**m.p.gamma[1]
    r = np.column_stack([z['bond_price'][0]-discount, *[
        z['entry_'+route][0]-discount*f['change_'+route] for route in support.route.ROUTES]])
    _real(r, (16, 4))
    for name, normalizer in (('raw_rows', 1.), ('scaled_rows', scale)):
        support.route.same(r.mean(axis=0)/normalizer, np.asarray(proof[name])[support.AXES])
    return r/np.minimum(1., scale)


def audit(t, x, v, v0s):
    """Audit the parent only. The caller verifies each ordered successor receipt."""
    _layout(t, x, v, v0s)
    with np.errstate(all='raise', under='ignore'):
        contexts = [_context(t, x[0], x[1], v[0], sign) for sign in SIGNS]
        original = [_evaluate(t, c, v[0], v[1], sign) for c, sign in zip(contexts, SIGNS, strict=True)]
        require(all(r['passed'] for r in original), 'Original root positive control')
        before = [_matrix(t, c, v[1], r) for c, r in zip(contexts, original, strict=True)]
        np.testing.assert_array_equal(*before)
        require(screen.peak(before[0].mean(0)) <= support.EPS, 'Uniform four-row positive control')

        renewed = [_evaluate(t, c, v[0], v0s, sign) for c, sign in zip(contexts, SIGNS, strict=True)]
        for old, new in zip(original, renewed, strict=True):
            for label in ('raw_rows', 'scaled_rows'):
                np.testing.assert_array_equal(np.asarray(old[label])[list(LOCAL)],
                                              np.asarray(new[label])[list(LOCAL)])
        after = [_matrix(t, c, v0s, r) for c, r in zip(contexts, renewed, strict=True)]
        np.testing.assert_array_equal(*after)
        bounds = support.interval(after[0])
    stage = 'consistent' if all(r['passed'] for r in renewed) else 'root_rejected'
    return dict(stage=stage, original=original, renewed=renewed,
                detail=rows.summarize([renewed]), bounds=bounds)

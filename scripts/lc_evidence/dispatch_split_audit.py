"""#785. Audit the split of new demand news given the original D history.

Authenticate both #607 roots before changing the kernel. The terminal
policy is still the original i1 policy. No continuation beyond level four
is inferred from this finite experiment.
"""
from dataclasses import asdict, is_dataclass
from itertools import product
from pathlib import Path

import numpy as np

from . import dispatch_local_audit as old
from .record import require


FILES = [*old.FILES, Path(__file__).resolve()]
SIGNS = np.array(list(product((-1., 1.), repeat=4)))
KEPT = SIGNS[1::2]
STATE = old.ck.threshold('transition')


def _stamp(value):
    """Immutable snapshots, including the contents of mutable anchor arrays."""
    if is_dataclass(value):
        return _stamp(asdict(value))
    if isinstance(value, dict):
        return tuple((k, _stamp(v)) for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(map(_stamp, value))
    if isinstance(value, np.ndarray):
        require(not value.dtype.hasobject, 'Numerical cache')
        return value.dtype.str, value.shape, value.tobytes()
    return value


def _cache(t):
    m, b = t.m, t.m.base_model
    require(t.clock is m and (t.id, t.ix, t.mode, t.kind, t.depth, t.closure, t.consumption,
            t.extra, t.ns, t.nu, t.adjust, t.lam) == (6, 1, 'near', 'near', 4, 'worker', 9,
            False, 27, 32, 1., 1.) and m.pickup_r == .09375 and m.flex_k == m.u
            and m.title_excluded == m.link == 0. and not hasattr(m, 'guard_rho')
            and not hasattr(b, '_local_dispatch_shift'), 'Original finite D model and continuation')
    # Empirical forwards attributes to PlantQueue. A local copy on the outer
    # object can make timed.transition and the actual successor disagree.
    shared = set(vars(m)) & set(vars(b))
    require(shared <= {'ns', 'nu', 'npositive', 'nbasis', 'center', 'scale', 'positive_anchor'}
            and m.p is b.p and m.primitive is b.primitive
            and (m.now, m.later, m.end) == (b.now, b.later, b.end)
            and np.array_equal(m.eps, SIGNS) and np.array_equal(m.prob, np.full(16, 1./16))
            and np.array_equal(t.prob, np.full(8, 1./8)), 'Unshadowed timing and original probabilities')
    require(t.policy.shape == (24, 27) and old.peak(t.policy[:, 23]) <= 1.e-11
            and np.array_equal(t.free, [3, 4, 7])
            and np.array_equal(t.fixed, np.delete(np.arange(26), t.free)),
            'Original i1 boundary, fixed controls and holdings')
    # t.change is the original, inactive homotopy cache (lambda is one).
    boundary = {k: getattr(t, k) for k in (
        'policy', 'h', 'center', 'unit', 'volume', 'var', 'prob', 'fixed', 'free',
        'change', 'artifact', 'origin', 'place', 'n')}
    outer = {k: v for k, v in vars(m).items() if not k.startswith('_')
             and k not in ('base_model', 'recover', 'conditions')}
    plant = {k: v for k, v in vars(b).items() if not k.startswith('_')
             and k not in ('p', 'now', 'later', 'end')}
    return _stamp((boundary, outer, plant))


def freeze(t, x0, key):
    """Use on an authenticated, installed BOTH root before the split."""
    require((key['id'], key['ix'], key['mode']) == (571, 1, 'near')
            and key['day'] in old.screen.model.lag.DAYS
            and type(key['layer']) is int
            and key['layer'] == (2 if key['day'] == '2026-03' else 1)
            and type(key['sign']) is int and key['sign'] in range(1, 16, 2)
            and x0.shape == (27,) and x0.dtype == np.float64
            and (t.m.now, t.m.later, t.m.end) == (1., 0., 0.), 'Unsplit #571 historical proposal')
    frozen = old.freeze(t, x0, key)
    frozen['cache'] = _cache(t)
    radius = np.array(t.m.p.shock_persistence[:2])*np.array(frozen['primitive'][:2])
    require(np.all(abs(np.asarray(key['delta'])) <= radius + STATE), 'Original narrow proposal bounds')
    return frozen


def _kernel(t, frozen):
    m = t.m
    expected = frozen['params'].copy()
    sigma = frozen['primitive']
    expected['shock_scales'] = (.5*sigma[0], *sigma[1:])
    require((m.now, m.later, m.end) == (.5, .5, 0.) and tuple(m.primitive) == sigma
            and asdict(m.p) == expected and _cache(t) == frozen['cache']
            and old.par.values(t) == frozen['base'], 'Split timing only, no rescaling or new boundary')


def _opening(frozen, side):
    key = frozen['key']
    sign = SIGNS[key['sign']-side]
    start = frozen['starts'][side].copy()
    # The old radius and both historical offsets stay at their old values.
    shift, cost = key['delta']
    full = np.asarray(frozen['primitive'])*sign
    require(old.peak(start[:4]-full-[shift, cost, 0., 0.], start[23:25]-[shift, 0.]) <= STATE,
            'Unsplit shock and history')
    start[0] = shift + .5*full[0]
    return start


def _path(x, v, frozen, side, anchor):
    """Derive demand directly from address bits, without decoding parent state 0."""
    initial = _opening(frozen, side)
    require(old.peak(x[0][0]-initial) <= STATE, 'Split only the fresh opening innovation')
    sigma = np.asarray(frozen['primitive'])
    persistence = np.asarray(frozen['params']['shock_persistence'])
    previous = initial[None, :4]
    news = np.array([SIGNS[frozen['key']['sign']-side, 0]*sigma[0]])
    maximum = 0.
    for j in range(4):
        history = previous*persistence
        history[:, 0] += .5*news
        shocks = np.tile(KEPT, (len(previous), 1))*sigma
        news = shocks[:, 0].copy()
        shocks[:, 0] *= .5
        previous = np.repeat(history, 8, axis=0)+shocks
        child = x[j+1]
        production = anchor[[0, 16]]*np.exp(v[j][:, [0, 16]])
        error = old.peak(child[:, :4]-previous, child[:, 23]-np.repeat(history[:, 0], 8),
                         child[:, 24], 2.*(child[:, 0]-child[:, 23])-news,
                         child[:, [4, 17]]-np.repeat(production, 8, axis=0))
        require(np.isfinite(error) and error <= STATE, 'Addressed signals and inherited production plan')
        maximum = max(maximum, error)
    return maximum


def verify(t, X, V, key, frozen):
    """Run under the split kernel. Rebuild all four transitions for both signs."""
    require(key == frozen['key'] and len(X) == len(V) == 5, 'Same #571 key and four transitions')
    _kernel(t, frozen)
    for j, (x, v) in enumerate(zip(X, V, strict=True)):
        for a, width in ((x, 27), (v, 32)):
            require(a.shape == (8**j, width) and a.dtype == np.float64 and np.isfinite(a).all(),
                    'Complete real finite layers')
    start = t.s
    require(start.shape == (27,) and np.array_equal(start, X[0][0]), 'Submitted split root')
    anchor = t.m.positive_anchor
    archive = _path(X, V, frozen, 0, anchor)
    rows = []
    try:
        for side in (0, 1):
            expected = _opening(frozen, side)
            t.s = start.copy()
            t.s[3] = expected[3]
            rebuilt = old.arrival.b.states(t, V)
            for j, (saved, layer) in enumerate(zip(X, rebuilt, strict=True)):
                gap = saved-layer
                gap[:, 3] -= side*2.*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**j
                require(old.peak(gap) <= STATE, 'Only the inherited collateral sign may differ')
            path = _path(rebuilt, V, frozen, side, anchor)
            # Original #607 economic equations, both supports, strict domains,
            # margins and worker leaf, plus #736 independent production rows.
            row = old._sign(t, rebuilt, V, key, key['sign']-side, expected)
            require(row['branches'] == 9360, 'All sixteen successors of each parent')
            row['maxima']['transition'] = max(row['maxima']['transition'], archive, path)
            rows.append(row)
    finally:
        t.s = start
    _kernel(t, frozen)
    return rows

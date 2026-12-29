"""#735. One log perturbation on an installed #607 i1_near BOTH tree.

The signed history and the continuation policy are held fixed. Only future
innovation sizes change for ore_sigma. For pickup_r, the initial split of the
same measured plant stock into free and paid goods changes with the assumed
opening cohort. This is not a perturbation at fixed historical title.
"""
from contextlib import contextmanager
from dataclasses import replace
from math import exp
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
NAMES = ('adjustment_q', 'k', 'chi', 'storage_linear', 'pickup_r',
         'demand_rho', 'ore_sigma', 'gamma_F')
STEPS = (-.001, -.0005, 0., .0005, .001)


def values(t):
    """Read effective nonlinear coefficients, including a shift while active."""
    m = t.m
    require(t.clock is m and 'pickup_r' in vars(m) and 'flex_k' in vars(m)
            and 'recover' in vars(m) and 'conditions' in vars(m), 'Install BOTH first')
    b = m.base_model
    p = b.p
    require(not {'p', 'k', 'chi', 'primitive', 'charge_store'}.intersection(vars(m))
            and m.p is p and b.charge_store == p.storage_linear
            and (b.now*b.primitive[0], *b.primitive[1:]) == tuple(p.shock_scales)
            and 0. < m.pickup_r < m.e*(1.-m.late) and m.flex_k == m.u > 0.
            and m.title_excluded == 0., 'Unshadowed plant parameters and consistent physical caches')
    fields = (p.adjustment_q, b.k, b.chi, p.storage_linear, m.pickup_r,
              p.shock_persistence[0], p.shock_scales[1], p.gamma[3])
    require(np.isfinite(fields).all() and min(fields) > 0. and fields[5] < 1.,
            'Finite positive log parameters and stable demand dynamics')
    return dict(zip(NAMES, map(float, fields), strict=True))


def _fixed(t):
    m, b = t.m, t.m.base_model
    keys = ((t, ('policy', 'h', 'center', 'unit', 'volume', 'prob', 'change')),
            (m, ('positive_anchor', 'scale', 'center', 'flex_k', 'title_excluded', 'link')),
            (b, ('eps', 'prob', 'positive_anchor', 'center', 'scale', 'marginal_scale',
                 'kI', 'qref', 'pref', 'now', 'later', 'end', 'u', 'loss', 'e', 'late', 'tau')))
    return (id(m.c0), id(b.anchor), m.c0.q, m.c0.spot, m.c0.flexible, m.c0.commitment,
            tuple((key, np.asarray(vars(obj)[key]).tobytes()) for obj, names in keys
                  for key in names if key in vars(obj)))


def _install(m, name, value):
    b = m.base_model
    p = b.p
    if name == 'pickup_r':
        m.pickup_r = value
    elif name in ('chi', 'k'):
        setattr(b, name, value)
    elif name in ('adjustment_q', 'storage_linear'):
        b.p = replace(p, **{name: value}).validate()
        if name == 'storage_linear':
            b.charge_store = value
    elif name == 'demand_rho':
        b.p = replace(p, shock_persistence=(value, *p.shock_persistence[1:])).validate()
    elif name == 'ore_sigma':
        # m is the nonlinear model, not the linear-policy factory. Preserve
        # the existing demand installments and both other shock scales.
        b.p = replace(p, shock_scales=(p.shock_scales[0], value, *p.shock_scales[2:])).validate()
        b.primitive = (b.primitive[0], value, *b.primitive[2:])
    else:
        require(name == 'gamma_F', 'Registered financial preference')
        b.p = replace(p, gamma=(*p.gamma[:3], value)).validate()


@contextmanager
def shift(t, name, step, x0):
    """Yield a private 27-vector for an original #607 opening, never a #571 opening."""
    require(isinstance(name, str) and name in NAMES and isinstance(step, (float, int, np.floating))
            and not isinstance(step, bool) and step in STEPS, 'One registered signed log step')
    require(isinstance(x0, np.ndarray) and x0.shape == (27,) and x0.dtype == np.float64
            and np.isfinite(x0).all() and x0[18] >= 0., 'Finite #607 opening and nonnegative free stock')
    initial = values(t)
    m, b = t.m, t.m.base_model
    require(t.mode == 'near' and getattr(t, 'ix', 1) == 1 and not t.extra and t.closure == 'worker'
            and t.lam == 1. and m.link == 0. and m.e == m.late == .25 and m.tau == .5
            and m.loss == m.p.inventory_survival == .99 and m.pickup_r == .09375
            and not hasattr(b, '_local_dispatch_shift') and m.ns == 27
            and np.array_equal(m.prob, np.full(16, 1./16.))
            and np.array_equal(t.prob, np.full(8, 1./8.)), 'Single shift at original BOTH settings')
    older = (x0[19]-(1.-m.late)*x0[5])/m.late
    require(min(x0[5], older) > 0., 'Two positive inherited orders')
    frozen, saved = _fixed(t), x0.copy()
    controls = ((b, 'p'), (b, 'primitive'), (b, 'k'), (b, 'chi'), (b, 'charge_store'),
                (m, 'pickup_r'), (t, 's'))
    previous = [(obj, key, vars(obj)[key]) for obj, key in controls]
    target = initial[name]*exp(float(step))
    b._local_dispatch_shift = name
    try:
        if step:
            _install(m, name, target)
        require(values(t) == {**initial, name: target}, 'Exactly one effective parameter changes')
        opening = saved.copy()
        opening[18] += (initial['pickup_r']-m.pickup_r)*older
        reserve = m.e*opening[19]/m.loss
        before = saved[18]+reserve+initial['pickup_r']*older
        after = opening[18]+reserve+m.pickup_r*older
        require(opening[18] >= 0. and abs(after-before) <= 1.e-13*max(1., before),
                'Same plant stock cannot be financed by negative free goods')
        t.s = opening.copy()
        yield opening
    finally:
        for obj, key, old in previous:
            setattr(obj, key, old)
        vars(b).pop('_local_dispatch_shift', None)
        require(all(vars(obj)[key] is old for obj, key, old in previous)
                and values(t) == initial and np.array_equal(saved, x0) and _fixed(t) == frozen,
                'Restore all parameters, inherited state, kernel, policy, limits and units')

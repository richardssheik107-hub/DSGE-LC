"""#662. Own production slots and ore left at both dates on matched signed paths."""
from pathlib import Path

import numpy as np

from . import dispatch_capacity_supply as supply
from .record import require


FILES = [*supply.FILES, Path(__file__).resolve()]
TOL = 1.e-10


def _real(a, shape):
    require(isinstance(a, np.ndarray) and a.shape == shape and a.dtype.kind in 'fiu'
            and np.isfinite(a).all(), 'Finite states, controls and physical quantities')
    return a


def _same(*errors):
    require(all(np.isfinite(e).all() and np.max(np.abs(e)) <= TOL for e in errors),
            'Matched transitions, inventory, customer lots and retained ore')


def _measure(t, x, z, previous, width):
    """Check each plant account before extracting capacity and carried ore."""
    m, n = t.m, len(x)
    a = m.p.inventory_survival
    data = supply.measure(t, x[:, :27], z)
    def inherited(name):
        return np.repeat(_real(previous[name], (n//width,)), width)

    for name in ('inv', 'plant_stock', 'gate_out', 'ds', 'picked', 'held', 'held_old', 'due_next'):
        _real(z[name], (n,))
    old, held_old = inherited('plant_stock'), inherited('held')
    due = (1.-m.late)*z['c']+m.late*x[:, 5]
    shifted = data['backlog']-data['defer']
    _same(x[:, 4]-inherited('q'), x[:, 5]-inherited('c'), x[:, 18]-inherited('inv'),
          x[:, 19]-inherited('due_next'), z['due_next']-due,
          z['held_old']-held_old, z['held']-m.pickup_r*x[:, 5],
          old-x[:, 18]-m.e*x[:, 19]/a-held_old,
          z['plant_stock']-z['inv']-m.e*due/a-z['held'],
          z['picked']-(x[:, 19]+shifted-z['held']+a*held_old),
          z['gate_out']-z['ds']-z['picked'], z['q']+a*old-z['plant_stock']-z['gate_out'],
          x[:, 25:27]-np.repeat(previous['raw_end'], width, axis=0),
          data['ore']-(1.+z['raw_end'])*m.feed0)
    require(min(old.min(), z['plant_stock'].min(), z['gate_out'].min()) > 0.,
            'Positive original physical levels')
    return data


def row(t, x, v, j, problem=None, X=None, V=None):
    """One entry per target node. All fields are unnormalized physical levels.

    Both room arrays retain signed roundoff, never pooled across owners.
    Future ore is the closing balance after each child's own scheduled output,
    in the original 16-shock order. No cross-child averaging or clipping.
    """
    m = t.m
    require(type(j) is int and j in (1, 2) and len(x) == len(v) == 5
            and m.e == m.late == .25 and m.pickup_r == .09375 and m.title_excluded == 0.
            and m.flex_k == m.u > 0. and 0. < m.p.inventory_survival <= 1.
            and np.array_equal(t.prob, np.full(8, .125))
            and np.array_equal(m.prob, np.full(16, 1./16)), 'Matched original BOTH support')
    for i in range(5):
        _real(x[i], (8**i, 27))
        _real(v[i], (8**i, 32))
    n = 8**j
    parent = t.allocation(x[j-1], v[j-1])
    original = _real(m.successors(x[j-1], parent), (n//8, 16, 27))
    _same(original[:, 1::2].reshape(n, 27)-x[j])
    surprise = problem is not None
    if surprise:
        require(problem.inner is t and problem.m is m and X is not None and V is not None
                and len(X) == len(V) == 5-j and np.array_equal(problem.start, x[j])
                and np.array_equal(X[0], x[j]), 'Same original parent before the surprise')
        for i in range(5-j):
            _real(X[i], (n*8**i, 27+int(i == 1)))
            _real(V[i], (n*8**i, 32+int(i == 0)))
        allocate = problem.allocation
    else:
        require(X is None and V is None, 'No replacement tree without a forest')
        X, V = x[j:], v[j:]
        allocate = t.allocation
    z = allocate(X[0], V[0])
    now = _measure(t, X[0], z, parent, 8)
    require(min(now['room_signed'].min(), now['toll_room_signed'].min()) >= -TOL,
            'Current capacity within the registered numerical band')
    y = _real(m.successors(X[0], z), (n, 16, 27))
    move = V[0][:, 32]*m.qref if surprise else np.zeros(n)
    _same(now['defer']-move, now['backlog'])
    if surprise:
        carried = np.broadcast_to(move[:, None, None], (n, 16, 1))
        y = np.concatenate((y, carried), axis=2)
    states = y.reshape(16*n, -1)
    _same(y[:, 1::2].reshape(X[1].shape)-X[1])
    full = allocate(states, np.repeat(V[1], 2, axis=0))
    stored = allocate(X[1], V[1])
    future = _measure(t, states, full, z, 16)
    saved = _measure(t, X[1], stored, z, 8)
    _same(future['defer'], future['backlog']-np.repeat(move, 16),
          future['ore_open']-np.repeat(now['ore'], 16, axis=0),
          future['ore']-future['ore_open']-future['ore_buy']+future['own'][:, :2])
    for a, b in ((future, saved), (full, stored)):
        fields = ('ore', 'ore_buy', 'room_signed', 'toll_room_signed', 'own', 'toll', 'backlog',
                  'defer') if a is future else ('q', 'inv', 'plant_stock', 'gate_out', 'held', 'ds')
        _same(*(a[k]-np.repeat(b[k], 2, axis=0) for k in fields))
    scale = np.repeat(parent['q'], 8)
    require(scale.min() > 0., 'Positive preceding production')
    return dict(room=now['room_signed'], ore=now['ore'], future=future['ore'].reshape(n, 16, 2),
                toll_room=now['toll_room_signed'], own=now['own'], q=z['q'], scale=scale,
                old=np.repeat(parent['plant_stock'], 8), free_gap=np.repeat(parent['inv'], 8)-z['inv'],
                stock=z['plant_stock'], gate=z['gate_out'])

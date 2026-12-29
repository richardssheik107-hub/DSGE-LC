"""#818. Can the original near-only portfolio survive a second maturity?

The far contract closes next month at that date's near quote. Frozen real
payoffs, frictionless monthly settlement and one shared gross quantity limit
per owner are conditional assumptions. Test first variations only.
"""
from pathlib import Path

import numpy as np

from . import dispatch_financing_ledger as ledger, live_interest
from .record import ROOT, require


rows = ledger.rows
FILES = list(dict.fromkeys([*ledger.FILES, *live_interest.FILES, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_v2_strip.py']))
TOL = 1.e-8
OWNERS = ('I', 'D', 'F')
FLAGS = ('any_out', 'same_out', 'out_I', 'out_D', 'out_F', 'same_out_I', 'same_out_D')
FIELDS = ('P', 'F', 'H', 'log_strip', 'limit', 'collateral_slack', 'near_error',
          'fold_error', 'vertex_error', 'any_out', 'same_out') + tuple(
    k+'_'+i for i in OWNERS for k in ('near', 'far', 'd1', 'd2', 'mass', 'h', 'kkt', 'vertex', 'out')
) + ('same_I', 'same_D', 'same_out_I', 'same_out_D')


def _peak(*arrays):
    """Per-address peak in a set of independent consistency checks."""
    return np.maximum.reduce([np.abs(a).reshape(len(a), -1).max(1) for a in arrays])


def _prices(t, z, full, saved, original):
    """All signs with current consumption vs. eight independent normalized sums."""
    n = len(z['forward'])
    p = t.m.p
    near, _, weight = rows.risk.screen.risk.pricing(p, z, full)
    mass = weight.sum(1)
    future = rows.real(full['forward'], (16*n,)).reshape(n, 16)
    require(future.min() > 0., 'Positive next near quotes for closing the far position')
    far = np.einsum('ijk,ij->ik', weight, future)/mass
    current = z['consumption'][:, 1:]
    later = saved['consumption'].reshape(n, 8, 4)[:, :, 1:]
    power = np.asarray(p.gamma[1:])
    k = later**(-power)
    folded_mass = p.beta*current**power*k.mean(1)
    def folded(y):
        return np.sum(k*y.reshape(n, 8, 1), axis=1)/k.sum(1)
    check = _peak(near-folded(saved['spot']), far-folded(saved['forward']),
                  far-near-folded(saved['forward']-saved['spot']), mass-folded_mass,
                  near-np.column_stack([original['value_'+i] for i in OWNERS]),
                  mass-np.column_stack([original['mass_'+i] for i in OWNERS]))
    require(np.isfinite(check).all() and check.max() <= TOL,
            'Full support and folded pricing agree in levels and spreads')
    return near, far, mass, check


def _deviations(near, far, F, h, limit):
    """Signed price gains per unit, and a separate full-limit support check.

    The four vertices evaluate the directional derivative along the segment
    to each vertex. Only an infinitesimal movement needs to be affordable.
    """
    H = far[:, 2]
    d1, d2 = near-F[:, None], far-H[:, None]
    kkt = np.abs(d2)-np.abs(d1)
    # For the zero-interior owner both gaps must be zero. For the industrial
    # owners the signed slope for a same-side switch is s*(d2-d1).
    side = np.array([-1., 1.])
    same = side*(d2[:, :2]-d1[:, :2])
    outside = kkt > TOL
    switch = same > TOL
    points = limit*np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    gains = ((points[:, 0]-h[:, :, None])*d1[:, :, None]+points[:, 1]*d2[:, :, None])
    vertex = gains.max(axis=2)
    # Exact support gain = old one-contract gain + extra gain from far.
    old = limit*np.abs(d1)-h*d1
    err = _peak(vertex-limit*np.maximum(kkt, 0.),
                vertex-old-limit*np.maximum(kkt, 0.),
                gains[:, 0, 3]-old[:, 0]-limit*same[:, 0],
                gains[:, 1, 2]-old[:, 1]-limit*same[:, 1])
    require(np.isfinite(err).all() and err.max() <= TOL and np.all(~switch | outside[:, :2])
            and not outside[:, 2].any(), 'Four vertices and same-side switches')
    return dict(H=H, d1=d1, d2=d2, kkt=kkt, same=same, out=outside,
                same_out=switch, vertex=vertex, vertex_error=err)


def extract(t, X, V, j):
    """Signed D/BOTH, positive collateral root. Return one row per target address.

    near/far are real price valuations. d1/d2 subtract F/H. kkt and same
    are signed per-unit slopes, vertex is a quantity times a price. All are
    divided by each owner's own E[M]. Flags use the price tolerance.
    """
    m, L = t.m, t.volume
    median = live_interest.prior()['near']['median']
    require(type(j) is int and j in (1, 2) and len(X) == len(V) == 5
            and t.closure == 'worker' and t.lam == 1. and m.e == m.late == .25
            and ledger.TOL == TOL and np.array_equal(m.eps, rows.sequence.contingent.SIGNS)
            and m.c0.q > 0. and abs(L/m.c0.q-median) < 1.e-12 and L > TOL,
            'Original near allowance and signed dynamic layers')
    require(rows.real(X[0], (1, 27))[0, 3] > 0., 'Positive collateral root')
    n = 8**j
    for level in (j, j+1):
        rows.real(X[level], (8**level, 27))
        rows.real(V[level], (8**level, 32))
    z = t.allocation(X[j], V[j])
    full, saved = rows._successors(t, X[j], z, X[j+1], V[j+1])
    rows.same(z['h'][:, :2]-V[j][:, 24:26],
              X[j+1][:, 11:14]-np.repeat(z['next_bonds'][:, :3], 8, axis=0),
              X[j+1][:, 14:16]-np.repeat(z['h'][:, :2], 8, axis=0),
              X[j+1][:, 16]-np.repeat(z['forward'], 8))
    # Keep both the #710 scaled projection and the #728 cash, collateral,
    # borrowing and owner-specific optimality checks on the original book.
    original = rows.risk.risk(t, z, full)
    book = ledger._ledger(m, X[j], z, full, np.full(3, L))
    require(all(np.all(book[k] == 1.) for k in ('ordered', 'I_short', 'D_long',
                                                'F_interior', 'F_zero'))
            and np.all(book['collateral_slack'] > 0.), 'Strict D allocation and collateral slack')
    near, far, mass, fold = _prices(t, z, full, saved, original)
    P, F, h = z['spot'], z['forward'], z['h']
    d = near-F[:, None]
    ne = _peak(h.sum(1), h-np.array([-L, L, 0.]), np.maximum(d[:, 0], 0.),
               np.minimum(d[:, 1], 0.), d[:, 2], L*np.abs(d)-h*d)
    require(ne.max() <= TOL, 'Original near price in native units')
    a = _deviations(near, far, F, h, L)
    result = dict(P=P, F=F, H=a['H'], log_strip=np.log(a['H']/F), limit=np.full(n, L),
                  collateral_slack=book['collateral_slack'], near_error=ne, fold_error=fold,
                  vertex_error=a['vertex_error'], any_out=a['out'][:, :2].any(1),
                  same_out=a['same_out'].any(1))
    for key, matrix in dict(near=near, far=far, mass=mass, h=h,
                            **{k: a[k] for k in ('d1','d2','kkt','vertex','out','same','same_out')}).items():
        for i in range(matrix.shape[1]):
            result[key+'_'+OWNERS[i]] = matrix[:, i]
    require(set(result) == set(FIELDS), 'Complete strip columns')
    return {k: rows.real(np.asarray(result[k], dtype=float), (n,)).copy() for k in FIELDS}

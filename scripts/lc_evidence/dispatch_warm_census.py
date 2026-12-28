"""#654. Independent worker accounts on the stored positive-sign representative.

The caller authenticates the source with six.signed, installs both and the
worker projection, and checks both collateral signs with guard.verify. Counts
here describe stored addresses once, with no separate acceptance decision.
"""
from pathlib import Path

import numpy as np

from . import dispatch_six as six, dispatch_terminal_guard as guard
from .record import require


FILES = list(dict.fromkeys([*six.FILES, *guard.FILES, Path(__file__).resolve()]))
PARENT_BATCH = 80
LEAF_BATCH = 768


def _addresses(prior_ids):
    require(isinstance(prior_ids, (tuple, list, np.ndarray))
            and (not isinstance(prior_ids, np.ndarray) or prior_ids.ndim == 1)
            and 0 < len(prior_ids) <= 8**guard.H
            and all(isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_))
                    and 0 <= int(i) < 8**guard.H for i in prior_ids),
            'Nonempty zero-based #637 worker addresses on the stored terminal layer')
    ids = np.asarray(prior_ids, dtype=np.intp)
    require(len(np.unique(ids)) == len(ids), 'Distinct original worker breaches')
    old = np.zeros(8**guard.H, dtype=bool)
    old[ids] = True
    return old


def _real(a, shape):
    require(isinstance(a, np.ndarray) and a.shape == shape and a.dtype.kind in 'fiu'
            and np.isfinite(a).all(), 'Complete finite worker and transition data')
    return a.astype(float, copy=False)


def _worker(s, z):
    n = len(s)
    wage, hours, price = (_real(z[k], (n,)) for k in ('w', 'nw', 'bond_price'))
    consumption, face = (_real(z[k], (n, 4))[:, 0] for k in ('consumption', 'next_bonds'))
    require(np.all(price > 0.), 'Positive bond price for face reconstruction')
    cash = s[:, 11] + wage*hours - consumption
    return face, guard.peak(cash-price*face), guard.peak(cash/price-face)


def audit(t, key, x, v, prior_ids):
    """Report gaps even on a finite candidate which fails a numerical gate.

    Compare each stored child with its own stored parent. The other collateral
    twin is checked by guard.verify and does not create another address.
    """
    require(all(isinstance(layers, (list, tuple)) and all(isinstance(a, np.ndarray)
                for a in layers) for layers in (x, v)), 'Arrays of states and controls')
    guard._layout(x, v)
    old = _addresses(prior_ids)
    screen = guard.screen
    screen.old.informed._index(key['sign'], range(1, 16, 2))
    base = screen.old.root(t, key['cover'], key['sign'], key['ratio'], key['delta'])
    opening = _real(screen.model.opening(t.m, base), (27,))
    initial_error = guard.peak(x[0][0]-opening, _real(t.s, (27,))-x[0][0])
    floor = float(t.m.p.debt_floors[0])
    require(np.isfinite(floor), 'Finite worker debt floor')
    tol = screen.ck.threshold('raw')
    dynamic_min = leaf_min = float('inf')
    transition_error = inheritance_error = budget_error = face_error = 0.
    transitions = nodes = leaves = dynamic_nonpositive = leaf_breaches = 0
    bound = retained = freed = still_below = 0
    with np.errstate(over='raise', divide='raise', invalid='raise'):
        for j, (layer, policy) in enumerate(zip(x, v, strict=True)):
            width = LEAF_BATCH if j == guard.H else PARENT_BATCH
            for start in range(0, len(layer), width):
                stop = min(len(layer), start+width)
                s = layer[start:stop]
                z = t.allocation(s, policy[start:stop])
                face, cash_gap, face_gap = _worker(s, z)
                nodes += len(s)
                budget_error = max(budget_error, cash_gap)
                face_error = max(face_error, face_gap)
                room = face-floor
                if j == guard.H:
                    leaves += len(s)
                    leaf_min = min(leaf_min, float(room.min()))
                    touched, below = abs(room) <= tol, room < -tol
                    prior = old[start:stop]
                    bound += int(touched.sum())
                    leaf_breaches += int(below.sum())
                    retained += int((prior & touched).sum())
                    freed += int((prior & (room > tol)).sum())
                    still_below += int((prior & below).sum())
                    continue
                dynamic_min = min(dynamic_min, float(room.min()))
                dynamic_nonpositive += int((room <= 0.).sum())
                full = _real(screen.timed.transition(t, s, z), (len(s), 16, 27))
                child = x[j+1][8*start:8*stop].reshape(len(s), 8, 27)
                transitions += 8*len(s)
                transition_error = max(transition_error, guard.peak(child-full[:, 1::2]))
                inheritance_error = max(inheritance_error, guard.peak(child[:, :, 11]-face[:, None]))
    previous = len(prior_ids)
    require(nodes == transitions+1 and leaves == 8**guard.H
            and retained+freed+still_below == previous, 'Complete stored address census')
    return dict(nodes=nodes, transitions=transitions, leaves=leaves,
                initial_error=initial_error, transition_error=transition_error,
                inheritance_error=inheritance_error, budget_error=budget_error,
                face_error=face_error, dynamic_min=dynamic_min,
                dynamic_nonpositive=dynamic_nonpositive, leaf_min=leaf_min,
                leaf_breaches=leaf_breaches, previous=previous, bound=bound,
                retained=retained, added=bound-retained, freed=freed,
                still_below=still_below, floor_error=max(0., -leaf_min))

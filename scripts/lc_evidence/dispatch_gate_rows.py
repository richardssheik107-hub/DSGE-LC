"""#669. Branchwise shipment and full physical plant-stock quantities."""
from pathlib import Path

import numpy as np

from . import dispatch_defer_compare as ledger
from .record import require


FILES = [*ledger.FILES, Path(__file__).resolve()]
FIELDS = ('b', 'gate', 'picked', 'flex', 'q', 'stock', 'loss')
real, check, repeat = ledger._real, ledger._check, ledger._extend


def _layout(states, controls, first=0, target=None):
    require(states is not None and controls is not None
            and len(states) == len(controls) == 5 - first, 'Complete registered tree layers')
    for i, (x, v) in enumerate(zip(states, controls, strict=True), start=first):
        carried = target is not None and i == target + 1
        real(x, (8 ** i, 27 + int(carried)))
        real(v, (8 ** i, 32 + int(i == target)))


def _gate(m, before, after, move):
    px, pv, allocate_prev = before
    x, v, allocate = after
    p, z = allocate_prev(px, pv), allocate(x, v)
    n = len(x)
    a, e, late, r = m.loss, m.e, m.late, m.pickup_r

    def get(name):
        result = z[name]
        real(result, (n,))
        return result

    def prev(name):
        result = p[name]
        real(result, (len(px),))
        return repeat(result)

    q_parent, c1, c2 = prev('q'), prev('c'), repeat(px[:, 5])
    due = (1. - late) * c1 + late * c2
    next_due = (1. - late) * get('c') + late * c1
    opening_reserve, reserve = e * due / a, e * next_due / a
    old_held, held = r * c2, r * c1
    opening = prev('inv') + opening_reserve + old_held
    stock = get('inv') + reserve + held
    q = get('q')

    # The opening advance is shared across titles and loses a fraction in
    # storage. Previously paid old lots survive and are picked this month.
    # The newly deferred first lot changes only freshly manufactured pickup.
    fresh = (1. - e) * due - move
    batch = fresh + reserve
    picked = a * opening_reserve + fresh - held + a * old_held
    flex = q + a * prev('inv') - get('inv') - batch
    gate = picked + flex
    loss = (1. - a) * opening

    require(min(val.min() for val in (q_parent, q, opening, stock, fresh, picked, flex)) > 0.
            and (move >= -1.e-8).all()
            and (move <= (1. - e) * (1. - late) * c1 + 1.e-8).all(),
            'Positive physical levels and eligible unmade first lots')
    expected = m.successors(px, p)[:, 1::2].reshape(n, 27)
    submitted_move = get('defer') if 'defer' in z else np.zeros(n)
    submitted_backlog = get('backlog') if 'backlog' in z else np.zeros(n)
    check(expected - x, x[:, 4] - q_parent, x[:, 5] - c1, x[:, 18] - prev('inv'),
          x[:, 19] - due, prev('due_next') - due, get('due') - due,
          get('due_next') - next_due, prev('held') - old_held, get('held_old') - old_held,
          get('held') - held, prev('client') - m.tau * opening_reserve,
          prev('earmarked') - (1. - m.tau) * opening_reserve, get('client') - m.tau * reserve,
          get('earmarked') - (1. - m.tau) * reserve, submitted_move - move, submitted_backlog,
          get('batch_new') - batch, prev('plant_stock') - opening, get('plant_stock') - stock,
          get('picked') - picked, get('ds') - flex, get('gate_out') - gate,
          (stock - opening) - (q - gate - loss))
    quantities = (opening, gate, picked, flex, q, stock, loss)
    return {k: val / q_parent for k, val in zip(FIELDS, quantities, strict=True)}


def rows(t, x, v, j, problem=None, X=None, V=None, Z=None, W=None):
    """Return target arrays in parent-major eight-innovation order.

    D uses only the original inputs. S supplies the #659 target suffix X,V.
    A supplies the full #664 X,V. A0 adds the original-policy #666 suffix Z,W,
    keeping the #664 parent and using the revoked target allocation. Each
    scenario is divided by its own same-history parent production. Both b and
    stock are levels; gate and loss are positive outflows.
    """
    require(type(j) is int and j in (1, 2), 'Registered target layer')
    _layout(x, v)
    m = t.m
    require(m.e == m.late == .25 and m.pickup_r == .09375 and m.tau == .5
            and 0. < m.loss <= 1. and m.qref > 0., 'Original BOTH contract and survival')

    before = (x[j - 1], v[j - 1], t.allocation)
    after = (x[j], v[j], t.allocation)
    move = np.zeros(8 ** j)
    if problem is None:
        require(X is V is Z is W is None, 'D has no option or revocation history')
    elif X is not None and len(X) == 5:
        require(problem.inner is t and problem.j == j, 'Registered announcement and original tree')
        _layout(X, V, target=j)
        require(np.array_equal(X[0], x[0]), 'Common original opening')
        for i in range(1, j + 1):
            check(X[i][:, :4] - x[i][:, :4], X[i][:, 23:25] - x[i][:, 23:25])
        before = (X[j - 1], V[j - 1], problem.allocation)
        if Z is None and W is None:
            after = (X[j], V[j], problem.allocation)
            cap = (1. - m.e) * (1. - m.late) * X[j][:, 5]
            move = np.clip(m.qref * V[j][:, 32], 0., cap)
            check(X[j + 1][:, 27] - repeat(move))
        else:
            _layout(Z, W, first=j)
            require(np.array_equal(Z[0], X[j]), 'Revocation keeps the announced target state')
            after = (Z[0], W[0], t.allocation)
    else:
        require(problem.inner is t and Z is W is None, 'Registered surprise and original tree')
        _layout(X, V, first=j, target=j)
        require(np.array_equal(X[0], x[j]) and np.array_equal(problem.start, x[j]),
                'Surprise keeps the original target state')
        after = (X[0], V[0], problem.allocation)
        move = m.qref * V[0][:, 32]
        check(X[1][:, 27] - repeat(move))
    return _gate(m, before, after, move)

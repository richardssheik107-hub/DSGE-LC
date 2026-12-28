"""#662. Within-node production and feed limits at fixed sales and ownership."""
from pathlib import Path

import numpy as np

from .record import require


HERE = Path(__file__).resolve().parent
FILES = [Path(__file__).resolve(), HERE / 'record.py', HERE / 'live_cap.py',
         HERE / 'live_cap_book.py', HERE / 'dispatch_defer_book.py']
ROUTES = ('sc', 'mica', 'salt')
LEDGER_TOL = 1.e-10
FACE_TOL = 1.e-8


def _real(value, shape, name):
    a = np.asarray(value)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'Expected finite real ' + name)
    return a


def _check(actual, expected, name):
    require(np.allclose(actual, expected, rtol=0., atol=LEDGER_TOL), name)


def measure(t, x, z):
    """Measure incremental own production at fixed activity, tolling and receipts.

    Route columns are spodumene, mica and salt lake. Ore columns cover the
    first two routes only, in model output-equivalent levels. Ore stocks include
    the unit offset in the model state. Only the ending stock remains available
    for extra production; ore already used is unavailable.

    The joint bound is the closure of feasible extra own tonnage under these
    constraints. A mineral route can attain its column bound only when that
    bound leaves strictly positive ore. The sum of the column bounds is
    attainable here only if every column can attain its own bound. Salt lake
    has an activity limit and no carried-ore equation in the model.
    """
    x = np.asarray(x)
    require(x.ndim == 2 and x.shape[1] == 27 and len(x) > 0,
            'Nonempty batch of the first 27 real state coordinates')
    n = len(x)
    _real(x, (n, 27), 'state')
    m = t.m
    other = _real(m.other, (3,), 'own slot shares')
    mix = _real(m.mix, (3,), 'toll route shares')
    unit = _real(m.feed0, (2,), 'ore conversion factors')
    require((other > 0.).all() and (mix > 0.).all() and (unit > 0.).all()
            and 0. < m.usable <= 1. and m.ded > 0., 'Positive production capacities')

    def column(field):
        return _real(z[field], (n,), field)

    def routes(field):
        return np.column_stack([column(field + '_' + route) for route in ROUTES])

    activity, output, toll = (routes(field) for field in ('a', 'q', 'toll'))
    total, total_toll = column('q'), column('toll')
    own = output - toll
    _check(output.sum(axis=1), total, 'Route output does not add to total output')
    _check(toll, total_toll[:, None] * mix, 'Route tolling does not match dedicated mix')
    _check(own.sum(axis=1), column('own'), 'Route own output does not add to own output')
    require((activity > 0.).all() and (own > 0.).all() and (toll > 0.).all(),
            'Positive current cell production and activity')

    room_signed = m.usable * activity * other - own
    toll_room_signed = m.usable * activity * m.ded * mix - toll
    spaces = _real(z['space'], (n, 6), 'reported line margins')
    _check(spaces, np.column_stack((room_signed, toll_room_signed)),
           'Reported line margins disagree with reconstructed capacities')
    require((room_signed >= -FACE_TOL).all() and (toll_room_signed >= -FACE_TOL).all(),
            'Current production exceeds a capacity face')
    # A boundary within the solver's feasibility tolerance has zero extra
    # headroom. Keep the signed measurements alongside the bounds.
    room = np.maximum(room_signed, 0.)
    toll_room = np.maximum(toll_room_signed, 0.)

    opening = x[:, 25:27]
    buy = _real(z['raw_buy'], (n, 2), 'ore receipts')
    use = own[:, :2] / unit
    end = opening + buy - use
    _check(_real(z['raw_start'], (n, 2), 'reported opening ore'), opening,
           'Opening ore does not match the real state')
    _check(_real(z['raw_use'], (n, 2), 'reported ore use'), use,
           'Ore use does not match own route production')
    _check(_real(z['raw_end'], (n, 2), 'reported ending ore'), end,
           'Own ore does not balance')
    ore_open, ore_buy, ore_use = (1. + opening) * unit, buy * unit, use * unit
    ore_available = ore_open + ore_buy
    ore = (1. + end) * unit
    require((ore_open > 0.).all() and (ore_buy > 0.).all() and (ore > 0.).all(),
            'Opening and ending ore stocks and receipts must be strictly positive')
    joint = room.copy()
    joint[:, :2] = np.minimum(room[:, :2], ore)
    joint_attained = np.ones((n, 3), dtype=bool)
    joint_attained[:, :2] = room[:, :2] < ore

    defer, backlog = (column(field) if field in z else np.zeros(n)
                      for field in ('defer', 'backlog'))
    require((defer >= -FACE_TOL).all() and (backlog >= -FACE_TOL).all(),
            'Negative deferred or carried tonnage')
    due = x[:, 19]
    due_next = (1. - m.late) * column('c') + m.late * x[:, 5]
    reserve = m.e * due_next / m.p.inventory_survival
    fresh = (1. - m.e) * due + backlog - defer
    batch = fresh + reserve
    unassigned = total - batch
    _check(column('due'), due, 'Allocation due disagrees with the unshifted state')
    _check(column('batch_new'), batch, 'New batch does not reflect the deferral clock')
    _check(total_toll, m.tau * batch, 'Substituted customer production in the batch')
    _check(column('unassigned'), unassigned, 'Unassigned own production does not balance')
    require((fresh > 0.).all() and (reserve > 0.).all() and (unassigned >= -FACE_TOL).all(),
            'Invalid batch quantities')

    return dict(room=room, toll_room=toll_room, room_signed=room_signed,
                toll_room_signed=toll_room_signed, ore=ore, ore_available=ore_available,
                ore_open=ore_open, ore_buy=ore_buy, ore_use=ore_use, joint=joint,
                joint_attained=joint_attained, own=own, toll=toll, batch=batch,
                unassigned=unassigned, defer=defer, backlog=backlog)

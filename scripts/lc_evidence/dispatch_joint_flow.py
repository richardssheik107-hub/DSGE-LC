"""#656. Joint production and warehouse flows on the matched #608 target histories."""
from pathlib import Path

import numpy as np

from . import delivery_informed_verify as informed
from .record import require


FILES = [*informed.FILES, Path(__file__).resolve()]
TOL = 1.e-10
ROUTES = ('q_sc', 'q_mica', 'q_salt')


def extract(t, X, V, j):
    """Return one array per field in original target-node order.

    All amounts are divided by the corresponding parent's LC production.
    Stock and route differences are in levels before division. Exit flows and
    losses retain their positive-outflow convention in the returned arrays.
    """
    require(j in (1, 2), 'Original #608 target layer')
    informed._layout(X, V)
    m = t.m
    survival, advance, late = m.loss, m.e, m.late
    require(0 < survival <= 1 and advance == late == .25, 'Original two-date dispatch contract')
    parent, now = (t.allocation(X[i], V[i]) for i in (j - 1, j))
    inherited, older = X[j], X[j - 1]

    def prev(name):
        return np.repeat(parent[name], 8)

    denom = prev('q')
    require(denom.shape == (len(inherited),) and np.isfinite(denom).all() and (denom > 0).all(),
            'One positive prior production level per child address')

    old_stock = prev('plant_stock')
    reserve = now['earmarked'] + now['client']
    c_prev, c_prev2 = prev('c'), np.repeat(older[:, 5], 8)
    planned_prev = prev('planned')
    due = (1. - late) * c_prev + late * c_prev2
    due_next = (1. - late) * now['c'] + late * c_prev
    batch = (1. - advance) * now['due'] + reserve
    loss = (1. - survival) * old_stock
    stock = now['plant_stock'] - old_stock
    route_change = [now[key] - prev(key) for key in ROUTES]

    residuals = np.stack([
        inherited[:, 4] - denom, inherited[:, 5] - c_prev,
        inherited[:, 17] - planned_prev, inherited[:, 18] - prev('inv'),
        inherited[:, 19] - due, prev('due_next') - due, now['due'] - due,
        now['held_old'] - prev('held'), now['due_next'] - due_next,
        reserve - advance * due_next / survival,
        now['batch_new'] - batch, now['q'] - batch - now['unassigned'],
        now['picked'] - (due - now['held'] + survival * prev('held')),
        now['gate_out'] - now['ds'] - now['picked'],
        stock - (now['q'] - now['ds'] - now['picked'] - loss),
        now['plant_stock'] - now['inv'] - reserve - now['held'],
        old_stock - prev('inv') - prev('earmarked') - prev('client') - prev('held'),
        sum(now[key] for key in ROUTES) - now['q'],
        sum(prev(key) for key in ROUTES) - denom,
        sum(route_change) - (now['q'] - denom),
    ])
    np.testing.assert_allclose(residuals / denom, 0., rtol=0., atol=TOL,
                               err_msg='Production, commitments and warehouse accounting')

    native = dict(q=now['q'], batch=batch, unassigned=now['unassigned'], due=now['due'],
                  picked=now['picked'], flex=now['ds'], loss=loss, stock=stock,
                  free_end=now['inv'], dq_spod=route_change[0], dq_mica=route_change[1],
                  dq_brine=route_change[2], q_growth=now['q'] - denom, c=now['c'],
                  c_prev=c_prev, c_prev2=c_prev2, planned_prev=planned_prev)
    return {key: value / denom for key, value in native.items()}

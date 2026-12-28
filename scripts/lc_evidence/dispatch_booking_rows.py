"""#704. Market, plant and booking quantities on the original target addresses."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import (dispatch_booking_archive as archive, dispatch_booking_cost as cost,
               dispatch_contingent_rows as contingent, dispatch_titles_rows as titles)
from .record import require


FIELDS = (*contingent.FIELDS, 'booked', 'booking_cost', 'ds', 'booking_gap', 'flex_price')
FILES = list(dict.fromkeys([*archive.FILES, *cost.FILES, *contingent.FILES, Path(__file__).resolve()]))


def extract(t, X, V, j):
    """Read a #703 tree while the caller keeps original BOTH installed.

    Return one array per field in parent-major physical shock order. Market
    fields follow #690. Quantities and costs remain in native model units,
    with booking_gap defined as actual flexible receipts less booked volume.
    """
    archive._layout(X, V, j)
    m = t.m
    require(m.carry and m.storage and m.e == m.late == .25 and m.tau == .5
            and m.pickup_r == .09375 and m.flex_k == m.u and m.title_excluded == 0.
            and 0. < m.loss <= 1. and np.isfinite(m.qref) and m.qref > 0.
            and np.array_equal(t.prob, np.full(8, .125))
            and np.array_equal(m.prob, np.full(16, .0625)), 'Preserve the original BOTH booking policy')
    h = X[j][:, 27]
    promised = np.repeat(V[j - 1][:, 32] * m.qref, 8)
    require((h >= 0.).all() and (promised >= 0.).all(), 'Nonnegative bookings on every branch')
    titles._same(h - promised)

    levels = []
    previous = None
    for i in range(j + 2):
        x, v = X[i][:, :27], V[i][:, :32]
        with cost.installed(t, h) if i == j else nullcontext():
            z = t.allocation(x, v)
            zero = np.zeros(len(x))
            titles._ledger(m, x, z, zero, zero, previous)
            if i < j + 1:
                successors = titles._real(m.successors(x, z), (len(x), 16, 27))
                titles._same(successors[:, 1::2].reshape(-1, 27) - X[i + 1][:, :27])
        if i != j:
            require('booked' not in z and 'booking_cost' not in z, 'Only the target incurs booking cost')
        levels.append(z)
        previous = z

    parent, z = levels[j - 1:j + 1]
    for data, n in ((parent, 8**(j - 1)), (z, 8**j)):
        for key in ('spot', 'forward', 'planned'):
            require((titles._real(data[key], (n,)) > 0.).all(), 'Positive plans and quotations')

    def prev(key):
        return np.repeat(parent[key], 8)

    ds, booked, bill, price = (titles._real(z[key], (8**j,)) for key in
                               ('ds', 'booked', 'booking_cost', 'flex_price'))
    gap = ds - booked
    excess = np.maximum(ds - m.c0.flexible, 0.)
    require((bill >= 0.).all() and (price > 0.).all(), 'Nonnegative booking cost and positive receiving price')
    titles._same(booked - h, bill - .5*m.u*gap**2,
                 price - (z['spot'] + m.flex_k*excess + m.u*gap),
                 z['dispatch_bill'] - (m.p.storage_linear*z['held'] + .5*m.flex_k*excess**2 + bill))
    plan, selected = prev('planned'), X[j][:, 17]
    titles._same(selected - plan)
    growth = [np.log(z[key] / prev(key)) for key in ('spot', 'q', 'plant_stock')]
    values = (*growth, np.log(z['forward'] / z['spot']), prev('q'), plan, np.zeros_like(plan), selected,
              z['q'], z['q_sc'], z['q_mica'], z['q_salt'], z['gate_out'], z['picked'], ds,
              z['plant_stock'], prev('plant_stock'), z['inv'], z['c'], prev('c'), z['planned'],
              z['batch_new'], z['unassigned'], booked, bill, ds, gap, price)
    return {key: titles._real(value, (8**j,)).copy() for key, value in zip(FIELDS, values, strict=True)}

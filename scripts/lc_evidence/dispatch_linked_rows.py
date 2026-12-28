"""#712. Follow a one-month #703 or #705 booking into its actual child."""
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import dispatch_booking_rows as booking, dispatch_sequence_rows as sequence
from .record import require


FILES = list(dict.fromkeys([*sequence.FILES, *booking.FILES, Path(__file__).resolve()]))
FIELDS = sequence.FIELDS
same, real = sequence.same, sequence.real


def extract(t, X, V, j):
    """Two #708 columns on each signed history, with the last shock fastest.

    The caller has installed BOTH and verified the appointment tree. Quantities
    remain in native levels. Only j has the additional state and receiving cost.
    """
    target = booking.extract(t, X, V, j)
    m = t.m
    require(np.array_equal(m.eps, sequence.contingent.SIGNS), 'Original collateral sign order')
    rows = []
    previous = None
    for i in range(4):
        x, v = X[i][:, :27], V[i][:, :32]
        with booking.cost.installed(t, X[j][:, 27]) if i == j else nullcontext():
            z = sequence.contingent._node(t, x, v)
            sequence._lines(m, z)
            if i == j:
                same(*(z[k]-target[k] for k in ('booked', 'booking_cost', 'flex_price', 'ds')),
                     z['batch_new']-target['batch'], z['planned']-target['forecast'],
                     np.repeat(previous['c'], 8)-target['prev_orders'],
                     *(z['q_'+k]-target[k] for k in sequence.ROUTES))
            else:
                require('booked' not in z and 'booking_cost' not in z, 'One appointment period')
            # Check all coordinates through the terminal transition. Never
            # evaluate the leaf as another realization or restart the child.
            y = real(m.successors(x, z), (len(x), 16, 27))[:, 1::2]
            same(y[:, :, 17]-z['planned'][:, None], y.reshape(-1, 27)-X[i+1][:, :27])
            if i == j-1:
                same(np.repeat(V[i][:, 32]*m.qref, 8)-X[j][:, 27])
        if i in (j, j+1):
            rows.append(sequence._row(m, x, previous, z))
        previous = z

    first, second = rows
    # #704 route fields are levels, whereas #708 reports growth by route.
    same(*(first[k]-target[k] for k in FIELDS if k in target and k not in sequence.ROUTES),
         first['plan']-target['selected'], second['plan']-np.repeat(target['forecast'], 8))
    return {k: real(np.column_stack((np.repeat(first[k], 8), second[k])), (8**(j+1), 2))
            for k in FIELDS}

"""#701. Route-local ore and eligible contract tonnage in the original D ledger."""

from pathlib import Path

import numpy as np

from . import dispatch_capacity_supply as supply
from .record import require


FILES = [*supply.FILES, Path(__file__).resolve()]
TOL = supply.LEDGER_TOL


def cells(t, x, z):
    """Return spodumene and mica columns in model output-equivalent levels.

    Lower and upper bound the route's own tonnage in the newly manufactured
    contract batch before any conversion. Room is only the dedicated toll
    capacity left after its original work. The bounds are separate projections
    of the same three-route ownership ledger and cannot be added across routes.
    """
    data = supply.measure(t, x, z)
    n = len(data['batch'])
    require((np.abs(data['defer']) <= TOL).all() and (np.abs(data['backlog']) <= TOL).all(),
            'Original D batch without rescheduling')

    toll = data['toll'].sum(axis=1)
    assigned = data['batch'] - toll
    free = data['unassigned']
    reported_toll = supply._real(z['toll'], (n,), 'total toll output')
    reported_assigned = supply._real(z['committed_own'], (n,), 'new own contract output')
    supply._check(toll, reported_toll, 'Toll route output does not add to the customer batch')
    supply._check(assigned, reported_assigned, 'New own contract output does not balance')
    supply._check(assigned + free, data['own'].sum(axis=1),
                  'New own contract and unassigned production do not add to own output')
    require((assigned > 0.).all() and (free > 0.).all(),
            'Positive new own contract and nonzero unassigned output')

    own = data['own'][:, :2]
    unassigned = np.repeat(free[:, None], 2, axis=1)
    lower = np.maximum(0., own - unassigned)
    upper = np.minimum(own, assigned[:, None])
    require((lower <= upper + TOL).all(), 'Nonempty route bounds for new contract output')
    supply._check(data['ore_open'] + data['ore_buy'] - data['ore_use'], data['ore'],
                  'Opening ore plus receipts less use does not add to closing ore')
    return dict(opening=data['ore_open'], arrivals=data['ore_buy'], use=data['ore_use'],
                closing=data['ore'], room=data['toll_room'][:, :2], lower=lower,
                upper=upper, own=own, unassigned=unassigned)

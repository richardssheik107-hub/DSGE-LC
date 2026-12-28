"""#665. Reconcile announced-minus-original contract flows on every target history.

Amounts at all three dates use the original #607 parent production as the unit.
The five market ratios retain their own denominators until explicitly converted.
The next_ columns are conditional means over eight children of each address.
These linear checks cannot detect offsetting errors *within* that child mean.
"""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
# Original BOTH technology: survival, reserve, second installment, tolling,
# and paid but not yet picked up per unit of the previous order.
A, E, L, T, R = .99, .25, .25, .5, .09375
QUANTITIES = tuple(('q q_sc q_mica q_salt own toll batch unassigned fresh reserve due picked '
                    'flex gate stock free held client earmarked stock_change loss c defer backlog').split())
REQUIRED = (QUANTITIES + tuple('next_'+k for k in QUANTITIES)
            + ('prev_c', 'prev_move', 'prev_q', 'prev_stock', 'prev_free',
               'old_ratio', 'new_ratio', 'old_base', 'new_base', 'new_scale'))


def audit(table):
    """Return absolute error maxima only. The release applies its original gates.

    The two orders entering today's due quantity can both change with notice.
    prev_move denotes the t-2 order difference, not an earlier deferral. Only
    the paid pickup lot survives storage. An unmade deferred ton returns whole.
    The table contains order differences, so it cannot certify the level cap,
    optimality, prices or planned output independently of the signed trees.
    """
    require(set(REQUIRED) <= table.keys(), 'Both dates, inherited orders and denominator bridges')
    data = {k: np.asarray(v) for k, v in table.items()}
    shape = data['c'].shape
    require(all(x.shape == shape and x.size and x.dtype.kind in 'fiu' and np.isfinite(x).all()
                for x in data.values()), 'Aligned nonempty finite real columns')
    d = {k: data[k].astype(float, copy=False) for k in REQUIRED}
    require(np.all(d['new_scale'] > 0.), 'Positive relative parent production')
    errors = {}

    def add(name, *residuals):
        peak = max(float(np.max(np.abs(x))) for x in residuals)
        require(np.isfinite(peak), 'Finite physical error')
        errors[name] = peak

    c2, c1, c, cn = (d[k] for k in ('prev_move', 'prev_c', 'c', 'next_c'))
    due = (1.-L)*c1+L*c2
    due1 = (1.-L)*c+L*c1
    due2 = (1.-L)*cn+L*c
    u = d['defer']
    add('defer_nonnegative', np.minimum(u, 0.))
    add('reversal', d['backlog'], d['next_defer'], d['next_backlog']-u)
    add('prev_stock', d['prev_stock']-d['prev_free']-E/A*due-R*c2)

    def date(prefix, recent, older, current, following, shift, free0, stock0):
        def f(k):
            return d[prefix+k]

        # Only the unmade first installment can shift. The old paid lot
        # reaches the buyer after storage loss. No new production pays it back.
        picked = (1.-L-R)*recent+(L+A*R)*older+shift
        fresh = (1.-E)*current+shift
        reserve = E/A*following
        batch = fresh+reserve
        # Flexible sales can draw free stock. Committed production includes
        # fresh deliveries and advance manufacture for the following month.
        other = f('flex')+f('free')-A*free0
        stock = f('free')+reserve+R*recent
        checks = dict(
            due=f('due')-current, picked=f('picked')-picked, held=f('held')-R*recent,
            fresh=f('fresh')-fresh, reserve=f('reserve')-reserve, batch=f('batch')-batch,
            client=f('client')-T*reserve, earmarked=f('earmarked')-(1.-T)*reserve,
            unassigned=f('unassigned')-other, own=f('own')-(1.-T)*batch-other,
            toll=f('toll')-T*batch, q=f('q')-batch-other,
            routes=f('q')-f('q_sc')-f('q_mica')-f('q_salt'),
            gate=f('gate')-f('flex')-picked, stock=f('stock')-stock,
            stock_change=f('stock_change')-stock+stock0, loss=f('loss')-(1.-A)*stock0,
            plant=f('q')+A*stock0-f('stock')-f('gate'))
        for name, residual in checks.items():
            add(prefix+name, residual)

    date('', c1, c2, due, due1, -u, d['prev_free'], d['prev_stock'])
    date('next_', c, c1, due1, due2, u, d['free'], d['stock'])

    # The option transfer cancels over the two dates, but endogenous orders,
    # flexible sales and inherited inventories need not return to baseline.
    add('two_month_picked', d['picked']+d['next_picked']
        -(1.-L-R)*(c1+c)-(L+A*R)*(c2+c1))
    add('two_month_batch', d['batch']+d['next_batch']-(1.-E)*(due+due1)-E/A*(due1+due2))
    add('two_month_gate', d['gate']+d['next_gate']-d['q']-d['next_q']
        -A*d['prev_stock']+(1.-A)*d['stock']+d['next_stock'])

    # Convert the new ratios to old-parent Q units before subtraction.
    scale = d['new_scale']
    add('parent_scale', scale-1.-d['prev_q'])
    add('opening_ratio', scale*d['new_base']-d['old_base']-d['prev_stock'])
    add('change_ratio', scale*d['new_ratio']-d['old_ratio']-d['stock_change'])
    add('closing_ratio', scale*(d['new_base']+d['new_ratio'])
        -d['old_base']-d['old_ratio']-d['stock'])
    return errors

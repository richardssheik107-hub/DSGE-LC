"""#707. Original D route production, market levels and carried-ore floors."""

from pathlib import Path

import numpy as np

from . import dispatch_capacity_supply as supply
from .record import require


HERE = Path(__file__).resolve().parent
FILES = [*supply.FILES, HERE/'dispatch_model.py', Path(__file__).resolve()]


def _routes(z, n):
    output = np.column_stack([supply._real(z['q_'+route], (n,), route)
                              for route in supply.ROUTES])
    supply._check(output.sum(axis=1), supply._real(z['q'], (n,), 'total production'),
                  'Route production does not add to total output')
    require((output > 0.).all(), 'Positive route production')
    return output


def _target(x, z, previous, survival):
    n = len(x)

    def level(allocation, key, size):
        result = supply._real(allocation[key], (size,), key)
        require((result > 0.).all(), 'Positive '+key+' levels')
        return result

    prev = np.repeat(_routes(previous, n//8), 8, axis=0)
    q = _routes(z, n)
    prev_stock = np.repeat(level(previous, 'plant_stock', n//8), 8)
    stock = level(z, 'plant_stock', n)
    gate, picked, flex = (level(z, key, n) for key in ('gate_out', 'picked', 'ds'))
    supply._check(x[:, 4], prev.sum(axis=1), 'Same-path prior production inherited at target')
    supply._check(gate, picked+flex, 'Plant gate must add the two pickup channels')
    supply._check(stock, survival*prev_stock+q.sum(axis=1)-gate, 'Plant stock flow does not balance')

    price = level(z, 'spot', n)
    old_price = np.repeat(level(previous, 'spot', n//8), 8)
    forward = level(z, 'forward', n)
    return dict(prev=prev, q=q, prev_stock=prev_stock, stock=stock, gate=gate,
                picked=picked, flex=flex, spot=np.log(price/old_price), basis=np.log(forward/price))


def extract(t, x, v, j):
    """Read the complete original both tree in parent-major eight-shock order.

    Output columns are spodumene, mica and salt lake. The two columns of floor
    are independent minima of native own-ore closing balances, including the
    target and the allocated terminal layer. Stock fields are physical levels.
    Free stock protection discounts each descendant back to the target in units
    of surviving physical inventory, with later production and flow fixed.
    """
    require(type(j) is int and j in (1, 2) and len(x) == len(v) == 5,
            'Original four-step D tree and registered target layer')
    m = t.m
    survival = m.p.inventory_survival
    require(m.e == m.late == .25 and m.pickup_r == .09375 and m.flex_k == m.u > 0.
            and m.title_excluded == 0. and 0. < survival == m.loss <= 1.
            and np.array_equal(t.prob, np.full(8, 1/8))
            and np.array_equal(m.prob, np.full(16, 1/16)), 'Original BOTH rule and probabilities')
    n = 8**j
    floor = np.full((n, 2), np.inf)
    free_floor = np.full(n, np.inf)
    previous = previous_ore = None
    for k, (state, control) in enumerate(zip(x, v, strict=True)):
        size = 8**k
        state = supply._real(state, (size, 27), 'state layer')
        control = supply._real(control, (size, 32), 'control layer')
        z = t.allocation(state, control)
        data = supply.measure(t, state, z)
        free = supply._real(z['inv'], (size,), 'free inventory')
        # Keep the signed solver result in both floors, including tiny negative
        # roundoff on a binding nonnegativity constraint. Never create extra room.
        require((free >= -supply.LEDGER_TOL).all(), 'Original signed free-inventory tolerance')
        require((data['defer'] == 0.).all() and (data['backlog'] == 0.).all(),
                'D has no rescheduled or carried contract tons')
        if k:
            supply._check(state[:, 25:27], np.repeat(previous['raw_end'], 8, axis=0),
                          'Ore closure must be inherited by each child')
            supply._check(data['ore_open'], np.repeat(previous_ore, 8, axis=0),
                          'Ore carry must conserve output-equivalent material')
            supply._check(state[:, 18], np.repeat(previous['inv'], 8),
                          'Free inventory must be inherited by each child')
        if k == j:
            out = dict(**data, **_target(state, z, previous, survival), free=free)
            fresh = (1.-m.e)*state[:, 19]
            out['fresh_limit'] = np.minimum((1.-m.tau)*fresh,
                                            (1.-m.share)*(out['flex']+fresh)-m.tau*fresh)
        if k >= j:
            floor = np.minimum(floor, data['ore'].reshape(n, -1, 2).min(axis=1))
            free_floor = np.minimum(free_floor, free.reshape(n, -1).min(axis=1)/m.loss**(k-j))
        previous, previous_ore = z, data['ore']

    return dict(out, floor=floor, free_floor=free_floor)

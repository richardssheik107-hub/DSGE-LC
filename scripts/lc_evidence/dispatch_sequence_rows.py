"""#708. Two successive dynamic realizations in one signed D or #689 tree."""
from pathlib import Path

import numpy as np

from . import dispatch_contingent_rows as contingent
from .record import require


FILES = [*contingent.FILES, Path(__file__).resolve()]
MARKET = contingent.MARKET
ROUTES = ('sc', 'mica', 'salt')
FIELDS = (*MARKET, *ROUTES, 'q', 'prev_q', 'gate', 'picked', 'flex', 'physical',
          'prev_physical', 'free', 'prev_free', 'toll', 'orders', 'unassigned', 'plan',
          'toll_sc', 'own_sc', 'prev_toll_sc', 'prev_own_sc')
same, real = contingent.same, contingent.titles._real


def _lines(m, z):
    """Dedicated toll production and remaining own output on the same line."""
    n = len(z['q'])
    toll = np.column_stack([real(z['toll_'+k], (n,)) for k in ROUTES])
    own = np.column_stack([z['q_'+k] for k in ROUTES])-toll
    same(toll-z['toll'][:, None]*m.mix, toll.sum(1)-z['toll'], own.sum(1)-z['own'])
    require(min(toll.min(), own.min()) > 0., 'Positive production from each ownership cell')


def _row(m, x, before, now):
    def prev(k):
        return np.repeat(before[k], 8)

    prior, stock = prev('plant_stock'), now['plant_stock']
    picked = x[:, 19]-m.pickup_r*prev('c')+m.loss*prev('held')
    same(x[:, 4]-prev('q'), x[:, 5]-prev('c'), x[:, 18]-prev('inv'),
         x[:, 19]-prev('due_next'), now['picked']-picked, now['gate_out']-picked-now['ds'],
         now['q']+m.loss*prior-stock-now['gate_out'],
         now['unassigned']+m.loss*prev('inv')-now['inv']-now['ds'])
    market = (np.log(now['spot']/prev('spot')), np.log(now['q']/prev('q')),
              np.log(stock/prior), np.log(now['forward']/now['spot']))
    routes = [np.log(now['q_'+k]/prev('q_'+k)) for k in ROUTES]
    values = (*market, *routes, now['q'], prev('q'), now['gate_out'], now['picked'], now['ds'],
              stock, prior, now['inv'], prev('inv'), now['toll'], now['c'], now['unassigned'],
              prev('planned'), now['toll_sc'], now['q_sc']-now['toll_sc'],
              prev('toll_sc'), prev('q_sc')-prev('toll_sc'))
    return dict(zip(FIELDS, values, strict=True))


def extract(t, X, V, j, problem=None):
    """Return two columns per measure, at j and j+1, with the last sign fastest.

    Inputs are already certified. The first reported plan is the posted
    midpoint even when the inherited state contains a selected schedule.
    The second plan is the ordinary target posted on that very first branch.
    """
    m = t.m
    require(type(j) is int and j in (1, 2) and len(X) == len(V) == 5
            and m.title_excluded == 0. and m.e == m.late == .25 and m.tau == .5
            and m.pickup_r == .09375 and 0. < m.loss <= 1. and m.qref > 0.
            and np.array_equal(m.eps, contingent.SIGNS) and np.array_equal(m.prob, np.full(16, 1./16))
            and np.array_equal(t.prob, np.full(8, .125)), 'Original BOTH support and two dynamic dates')
    owner = t if problem is None else problem
    if problem is not None:
        require(problem.inner is t and problem.m is m and problem.j == j
                and problem.arm in ('demand', 'material') and problem.axis == int(problem.arm == 'material')
                and np.array_equal(problem.start, X[0]), 'Same #689 opening, target and designated sign')
    for i, (x, v) in enumerate(zip(X, V, strict=True)):
        real(x, (8**i, 27))
        real(v, (8**i, 32+int(problem is not None and i == j-1)))

    rows = []
    previous = None
    for i in range(j+2):
        z = contingent._node(owner, X[i], V[i])
        _lines(m, z)
        # Check every state coordinate through the second month's outgoing
        # edge. At j=2 this reaches the leaf without treating it as a flow.
        y = real(m.successors(X[i], z), (8**i, 16, 27))[:, 1::2].copy()
        same(y[:, :, 17]-z['planned'][:, None])
        if problem is not None and i == j-1:
            y[:, :, 17] += z['menu'][:, None]*m.eps[None, 1::2, problem.axis]
        same(y.reshape(-1, 27)-X[i+1])
        if i >= j:
            rows.append(_row(m, X[i], previous, z))
        previous = z
    first, second = rows
    return {k: real(np.column_stack((np.repeat(first[k], 8), second[k])), (8**(j+1), 2))
            for k in FIELDS}

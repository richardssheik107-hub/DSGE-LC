"""#664. Announced option and original BOTH tree on the same innovation histories."""
from pathlib import Path

import numpy as np

from . import dispatch_defer_compare as compare
from .record import require


FILES = [*compare.FILES, Path(__file__).resolve()]
PREV = ('prev_c', 'prev_planned', 'prev_q', 'prev_stock', 'prev_free',
        'prev_logspot', 'prev_logbasis', 'prev_move')
KEYS = compare.KEYS + PREV
EXTRA = ('old_ratio', 'new_ratio', 'old_base', 'new_base', 'new_scale')
market = compare.market
check, repeat = compare._check, compare._extend


def _opening(m, x, z):
    """The common initial stock is inherited, but opening actions may change."""
    a, l, e, r = m.loss, m.late, m.e, m.pickup_r
    c1, due = x[:, 5], x[:, 19]
    old = r*(due-(1.-l)*c1)/l
    held = r*c1
    initial = x[:, 18]+e*due/a+old
    nxt = (1.-l)*z['c']+l*c1
    reserve = e*nxt/a
    batch = (1.-e)*due+reserve
    check(z['due']-due, z['due_next']-nxt, z['held']-held, z['held_old']-old,
          z['picked']-(due-held+a*old), z['gate_out']-z['picked']-z['ds'],
          z['client']-m.tau*reserve, z['earmarked']-(1.-m.tau)*reserve,
          z['plant_stock']-z['inv']-reserve-held, z['batch_new']-batch,
          z['q']-batch-z['unassigned'], z['toll']-m.tau*batch, z['q']-z['own']-z['toll'],
          z['q']-z['q_sc']-z['q_mica']-z['q_salt'],
          z['q']+a*initial-z['plant_stock']-z['gate_out'])


def _history(m, j, x, v, allocate, announced):
    """Rebuild every used link through the reversal month under its own controls."""
    for i in range(5):
        compare._real(x[i], (8**i, 27+int(announced and i == j+1)))
        compare._real(v[i], (8**i, 32+int(announced and i == j)))
    nodes, flows = [], {}
    # #664 column 32 is the unconstrained projection coordinate xi.
    # Unlike #659 it is not the normalized physical deferral itself.
    cap = (1.-m.e)*(1.-m.late)*x[j][:, 5]
    move = np.clip(v[j][:, 32]*m.qref, 0., cap) if announced else np.zeros(8**j)
    for i in range(j+2):
        z = allocate(x[i], v[i])
        u = move if i == j else np.zeros(8**i)
        b = repeat(move) if i == j+1 else np.zeros(8**i)
        if announced:
            check(z['defer']-u, z['backlog']-b)
            if i == j+1:
                check(x[i][:, 27]-b)
        if i:
            expected = m.successors(x[i-1], nodes[-1])[:, 1::2].reshape(-1, 27)
            check(expected-x[i][:, :27])
            flows[i] = compare._account(m, nodes[-1], x[i], z, u, b)
        else:
            _opening(m, x[i], z)
        nodes.append(z)
    levels = {k: market.levels(nodes[k], market.model.observed(m, nodes[k])) for k in (j-1, j)}
    values, = market.market.transitions(levels, j, 1)
    compare._real(values, (8**j, 4))
    return nodes[j-1], flows[j], flows[j+1], values


def paths(problem, x, v, X, V):
    """Return the two #608 target arrays and the announcement minus baseline table.

    Physical differences use original parent Q at both dates. Each market
    vector and each stock ratio uses that tree's own parent. prev_move is
    the t-2 order difference, zero for a target one month from the opening.
    """
    t, j = problem.inner, problem.j
    m = t.m
    require(type(j) is int and j in (1, 2) and len(x) == len(v) == len(X) == len(V) == 5
            and np.array_equal(x[0], X[0]) and np.array_equal(t.prob, np.full(8, .125))
            and m.title_excluded == 0. and m.e == m.late == .25 and m.tau == .5
            and m.pickup_r == .09375 and 0. < m.loss <= 1., 'Same original opening and BOTH arm')
    p, old, later, before = _history(m, j, x, v, t.allocation, False)
    P, new, future, after = _history(m, j, X, V, problem.allocation, True)
    for i in range(1, j+2):
        check(X[i][:, :4]-x[i][:, :4], X[i][:, 23:25]-x[i][:, 23:25])
    n = 8**j
    scale, current = repeat(p['q']), repeat(P['q'])
    now = compare._delta(old, new, scale)
    following = compare._delta(later, future, repeat(scale))
    prev = {'prev_'+name: repeat(P[key]-p[key])/scale for name, key in
            (('c', 'c'), ('planned', 'planned'), ('q', 'q'), ('stock', 'plant_stock'), ('free', 'inv'))}
    prev.update(prev_logspot=repeat(np.log(P['spot'])-np.log(p['spot'])),
                prev_logbasis=repeat(np.log(P['forward']/P['spot'])-np.log(p['forward']/p['spot'])),
                prev_move=repeat(X[j-1][:, 5]-x[j-1][:, 5])/scale if j == 2 else np.zeros(n))
    ratios = dict(old_ratio=old['stock_change']/scale, new_ratio=new['stock_change']/current,
                  old_base=repeat(p['plant_stock'])/scale, new_base=repeat(P['plant_stock'])/current,
                  new_scale=current/scale)

    # The option is known at the opening. Both previously contracted lots
    # can therefore differ if the target is the delayed second month.
    a, e, l, r = m.loss, m.e, m.late, m.pickup_r
    c1, c2 = prev['prev_c'], prev['prev_move']
    check(prev['prev_stock']-prev['prev_free']-e/a*((1.-l)*c1+l*c2)-r*c2,
          now['due']-(1.-l)*c1-l*c2, now['held']-r*c1,
          now['picked']+now['defer']-(1.-l-r)*c1-(l+a*r)*c2,
          now['stock']-now['free']-e/a*((1.-l)*now['c']+l*c1)-r*c1,
          now['gate']-now['q']-a*prev['prev_stock']+now['stock'],
          following['backlog']-repeat(now['defer']),
          following['picked']-following['backlog']-repeat((1.-l-r)*now['c']+(l+a*r)*c1),
          following['gate']-following['q']-a*repeat(now['stock'])+following['stock'],
          ratios['new_scale']-1.-prev['prev_q'],
          ratios['new_ratio']*ratios['new_scale']-ratios['old_ratio']-now['stock_change'],
          ratios['new_base']*ratios['new_scale']-ratios['old_base']-prev['prev_stock'],
          after[:, 0]-before[:, 0]-now['logspot']+prev['prev_logspot'],
          after[:, 1]-before[:, 1]-np.log(new['q']/old['q'])+np.log(ratios['new_scale']),
          after[:, 2]-np.log1p(ratios['new_ratio']/ratios['new_base']),
          before[:, 2]-np.log1p(ratios['old_ratio']/ratios['old_base']),
          after[:, 3]-before[:, 3]-now['logbasis'])
    table = dict(now)
    table.update({'next_'+k: val.reshape(n, 8).mean(1) for k, val in following.items()})
    table.update(prev)
    table.update(ratios)
    require(tuple(table) == KEYS+EXTRA, 'Physical and market comparison columns')
    for val in table.values():
        compare._real(val, (n,))
    return before, after, table
